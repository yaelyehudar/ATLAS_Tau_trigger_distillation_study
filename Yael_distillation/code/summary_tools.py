"""
Tables and plots for the notebooks in Yael_tests/ (Distillation_summary.ipynb, Distillation_net_size_sweep.ipynb).

Reads only the SAVED results (metrics.json and curves.npz of every run) - nothing is trained here.

    runs/                        sample data, seed 42 (Runs 1-3)
    run_full_data/teacher_mlp    full-data teacher (Run 5), also holds the TOB pT cut result
    run_full_data/seed_sweep     8x4, alpha 0 and 0.5, 7 seeds (Run 6)
    run_full_data/alpha_sweep    8x4, alpha 0.25 / 0.75 / 1 (Run 7)
    run_full_data/temp_sweep     8x4, alpha 0.75, T 2 / 4 (Run 8)
    run_full_data/small_net      4x2 (Run 9, + alpha 1 for Run 10)
    run_full_data/net_size_sweep 12x6, 16x8, 24x12 (Run 10), and 16x8, 24x12 trained alone like the teacher

Names
    baseline              = the TOB pT cut: no network, the trigger decision from the TOB pT alone
    student alpha=0       = a student network trained alone, without the teacher (batch size 256)
    alone like teacher    = a network trained alone with the teacher's settings (batch size 1024)
    teacher               = the 32x16 teacher (2,049 parameters, one run)

Conventions
    efficiency            = test (or validation) tau efficiency at 0.5% background-event FPR, in %
    validation            = validation efficiency at the best epoch (the epoch whose weights are kept)
    vs baseline / teacher = efficiency minus the TOB pT cut / minus the teacher, in pp (mean over seeds)
    gain                  = distillation gain: distilled student minus student alpha=0 of the same
                            network and seed (paired), in pp
    +- (gain, vs ...)     = standard error over the seeds (std / sqrt(n))
    +- (efficiency)       = std over the seeds
"""
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import efficiency_vs_pt

HERE = Path(__file__).resolve().parent
FULL = HERE / "run_full_data"
SAMPLE = HERE / "runs"
TEACHER_FULL = FULL / "teacher_mlp"
TEACHER_SAMPLE = SAMPLE / "teacher_mlp"
REGIONS = ["25-32", "32-40", "40-60", "60-120"]
SEEDS3 = [1, 42, 123]
SEEDS7 = [1, 2, 3, 4, 42, 123, 456]
BASELINE = "baseline: TOB pT cut"
TEACHER = "teacher 32x16"

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", None)


# --------------------------------------------------------------------------- loading
def _row(metrics_file):
    m = json.loads(metrics_file.read_text())
    best = next(h for h in m["history"] if h["epoch"] == m["best_epoch"])
    row = {
        "data": "sample" if "sample" in str(m.get("data_dir", "")) else "full",
        "network": "x".join(map(str, m["hidden_layers"])) if m.get("hidden_layers") else m.get("model"),
        "recipe": "teacher" if "_teacher_recipe_" in metrics_file.parent.name else "student",
        "params": m["parameters"],
        "alpha": float(m.get("alpha", 0.0)),
        "T": float(m.get("temperature", 1.0)),
        "seed": m.get("init_seed"),
        "best_epoch": m["best_epoch"],
        "val": 100 * best["val_efficiency"],
        "test": 100 * m["test_global_efficiency"],
        "fpr": 100 * m["test_achieved_fpr"],
        "path": metrics_file.parent,
    }
    row.update({r: 100 * m["test_regions"][r] for r in REGIONS})
    return row


def load_students():
    """Every saved student run (sample and full data) in one table."""
    files = sorted(SAMPLE.glob("student_*/metrics.json")) + sorted(FULL.glob("*/student_*/metrics.json"))
    df = pd.DataFrame([_row(f) for f in files])
    df.loc[df.alpha == 0, "T"] = 1.0          # T has no effect without the teacher
    return df


def load_teacher(full=True):
    """The teacher's metrics and the TOB pT cut (the baseline) on the same test set."""
    d = TEACHER_FULL if full else TEACHER_SAMPLE
    row = _row(d / "metrics.json")
    row["network"] = TEACHER
    tob = json.loads((d / "tob_baseline.json").read_text())
    tob_row = {"test": 100 * tob["test_global_efficiency"], "fpr": 100 * tob["test_achieved_fpr"],
               **{r: 100 * tob["test_regions"][r] for r in REGIONS}}
    return row, tob_row


# --------------------------------------------------------------------------- settings
def S(alpha, T=1.0, network="8x4", tag="", recipe="student"):
    """One trained setting. tag is a short note shown in the tables, e.g. 'chosen on validation'.
    recipe='teacher': trained alone with the teacher's settings (alpha must be 0)."""
    alpha, T = float(alpha), float(T) if alpha else 1.0
    if recipe == "teacher":
        name = f"{network}, alone like teacher"
    else:
        name = f"{network}, " + ("student α=0" if alpha == 0 else f"α={alpha:g}, T={T:g}")
    return {"alpha": alpha, "T": T, "network": network, "recipe": recipe,
            "label": name + (f"  [{tag}]" if tag else "")}


def _runs(df, s, seeds, data="full"):
    sel = df[(df.data == data) & (df.network == s["network"]) & (df.alpha == s["alpha"])
             & (df["T"] == s["T"]) & (df.recipe == s.get("recipe", "student")) & (df.seed.isin(seeds))]
    return sel.drop_duplicates("seed").set_index("seed").sort_index()


def _pm(mean, err, digits=2, sign=False):
    f = f"{{:{'+' if sign else ''}.{digits}f}}"
    if err is None or not np.isfinite(err):
        return f.format(mean)
    return f"{f.format(mean)} ± {err:.{digits}f}"


def _gain(a, b, col):
    """Paired difference a - b over the seeds both have: mean, standard error, seeds > 0, n."""
    common = a.index.intersection(b.index)
    d = a.loc[common, col] - b.loc[common, col]
    n = len(d)
    se = d.std() / np.sqrt(n) if n > 1 else np.nan
    return d.mean(), se, int((d > 0).sum()), n


def _se(x):
    return x.std() / np.sqrt(len(x)) if len(x) > 1 else np.nan


# --------------------------------------------------------------------------- tables
def compare_table(df, settings, seeds=SEEDS3, data="full", teacher=True):
    """Validation and test efficiency (mean ± std over seeds), the difference to the baseline (TOB pT cut)
    and to the teacher, and the distillation gain vs the student α=0 of the same network and seed.
    The baseline and the teacher are the first two rows."""
    t, tob = load_teacher(full=data == "full")
    E, B, TT = "efficiency [%]", "vs baseline [pp]", "vs teacher [pp]"
    G, N = "gain vs student α=0 [pp]", "seeds with gain > 0"
    rows = []
    if teacher:
        rows.append({("", "setting"): f"{BASELINE} (no network)", ("", "params"): "–", ("", "seeds"): "–",
                     ("Validation", E): "–", ("Test", E): f"{tob['test']:.2f}",
                     ("Test", TT): f"{tob['test'] - t['test']:+.2f}"})
        rows.append({("", "setting"): f"{TEACHER} (1 run)", ("", "params"): f"{t['params']:,}", ("", "seeds"): "1",
                     ("Validation", E): f"{t['val']:.2f}", ("Test", E): f"{t['test']:.2f}",
                     ("Test", B): f"{t['test'] - tob['test']:+.2f}"})
    for s in settings:
        r = _runs(df, s, seeds, data)
        if r.empty:
            rows.append({("", "setting"): s["label"], ("Test", E): "not trained"})
            continue
        base = _runs(df, S(0, network=s["network"]), seeds, data)
        row = {("", "setting"): s["label"], ("", "params"): f"{int(r.params.iloc[0]):,}", ("", "seeds"): str(len(r))}
        for part, col in (("Validation", "val"), ("Test", "test")):
            row[(part, E)] = _pm(r[col].mean(), r[col].std()) if len(r) > 1 else f"{r[col].iloc[0]:.2f}"
            if part == "Test":
                row[(part, B)] = _pm(r[col].mean() - tob["test"], _se(r[col]), sign=True)
            row[(part, TT)] = _pm(r[col].mean() - t[col], _se(r[col]), sign=True)
            if s["alpha"] > 0:
                m, se, npos, n = _gain(r, base, col)
                row[(part, G)] = _pm(m, se, sign=True)
                row[(part, N)] = f"{npos}/{n}"
        rows.append(row)
    out = pd.DataFrame(rows)
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    order = [c for c in [("", "setting"), ("", "params"), ("", "seeds"),
                         ("Validation", E), ("Validation", TT), ("Validation", G), ("Validation", N),
                         ("Test", E), ("Test", B), ("Test", TT), ("Test", G), ("Test", N)] if c in out.columns]
    out = out[order].fillna("–").set_index(("", "setting"))
    out.index.name = None
    return out


def region_table(df, settings, seeds=SEEDS3, data="full"):
    """Test efficiency per truth-pT region: baseline (TOB pT cut), teacher and student α=0 in %;
    distilled settings as the gain vs the student α=0 of the same seed, in pp."""
    t, tob = load_teacher(full=data == "full")
    rows = {f"{BASELINE} [%]": {r: f"{tob[r]:.2f}" for r in REGIONS},
            f"{TEACHER} [%]": {r: f"{t[r]:.2f}" for r in REGIONS}}
    for s in settings:
        r = _runs(df, s, seeds, data)
        if r.empty:
            continue
        if s["alpha"] == 0:
            rows[s["label"] + " [%]"] = {g: f"{r[g].mean():.2f}" for g in REGIONS}
        else:
            base = _runs(df, S(0, network=s["network"]), seeds, data)
            vals = {}
            for g in REGIONS:
                m, se, npos, n = _gain(r, base, g)
                vals[g] = _pm(m, se, sign=True) + (f" ({npos}/{n})" if n > 1 else "")
            rows[s["label"] + " gain vs student α=0 [pp]"] = vals
    out = pd.DataFrame(rows).T
    out.columns = [f"{g} GeV" for g in REGIONS]
    return out


def choose(df, values, key="alpha", fixed=None, seeds=SEEDS3, network="8x4"):
    """Mean validation and test efficiency for each value of alpha (or T), and the best value
    chosen on validation and on test. fixed = the other parameter, e.g. {'alpha': 0.75} for a T scan."""
    fixed = fixed or {}
    rows = []
    for v in values:
        p = {"alpha": fixed.get("alpha", 0), "T": fixed.get("T", 1), key: v}
        r = _runs(df, S(p["alpha"], p["T"], network), seeds)
        if len(r) == len(seeds):
            rows.append({key: v, "validation [%]": r.val.mean(), "test [%]": r.test.mean()})
    t = pd.DataFrame(rows).set_index(key)
    best = {"validation": t["validation [%]"].idxmax(), "test": t["test [%]"].idxmax()}
    t["chosen on"] = ["validation + test" if (v == best["validation"] and v == best["test"])
                      else "validation" if v == best["validation"]
                      else "test" if v == best["test"] else "" for v in t.index]
    return best, t.round(2)


def best_settings(df, seeds=SEEDS3):
    """The settings chosen in the study, once on VALIDATION (the correct way) and once on TEST
    (for reference only: choosing on test makes the test result optimistic).
        alpha:   alpha scan at T = 1 (Run 7)
        alpha_T: every trained (alpha, T) of the 8x4 with all seeds (Runs 7-8)"""
    a, _ = choose(df, [0.25, 0.5, 0.75, 1.0], seeds=seeds)
    combos = (df[(df.data == "full") & (df.network == "8x4") & (df.alpha > 0) & df.seed.isin(seeds)]
              .groupby(["alpha", "T"]).agg(n=("seed", "nunique"), val=("val", "mean"), test=("test", "mean")))
    combos = combos[combos.n == len(seeds)]
    return {"alpha": {k: float(v) for k, v in a.items()},
            "alpha_T": {"validation": tuple(map(float, combos.val.idxmax())),
                        "test": tuple(map(float, combos.test.idxmax()))}}


def scan_settings(df, values, key="alpha", fixed=None, seeds=SEEDS3, network="8x4"):
    """Student α=0 + one setting per value of alpha (or T), tagged with the choice made on validation/test."""
    fixed = fixed or {}
    best, _ = choose(df, values, key, fixed, seeds, network)
    out = [S(0, network=network)]
    for v in values:
        p = {"alpha": fixed.get("alpha", 0), "T": fixed.get("T", 1), key: v}
        tags = [f"chosen on {w}" for w in ("validation", "test") if best[w] == v]
        out.append(S(p["alpha"], p["T"], network, " + ".join(tags)))
    return out


def summary_table(df):
    """One line per study (test efficiency, %): baseline (TOB pT cut), student α=0, setting chosen on
    validation, setting chosen on test (gain vs student α=0 in brackets) and teacher."""
    t, tob = load_teacher()
    ts, tobs = load_teacher(full=False)
    b = best_settings(df)
    lines = []

    def eff(s, seeds, data):
        r = _runs(df, s, seeds, data)
        if r.empty:
            return "not trained"
        if s["alpha"] == 0:
            return f"{r.test.mean():.2f}"
        m, se, npos, n = _gain(r, _runs(df, S(0, network=s["network"]), seeds, data), "test")
        return f"{r.test.mean():.2f} ({m:+.2f})"

    def line(study, seeds, net, val, test, teacher_test, tob_test, data="full"):
        sv, st_ = S(*val, network=net), S(*test, network=net)
        lines.append({"study": study, "seeds": len(seeds), BASELINE: f"{tob_test:.2f}",
                      "student α=0": eff(S(0, network=net), seeds, data),
                      "chosen on validation": f"{sv['label'].split(', ', 1)[1]}: {eff(sv, seeds, data)}",
                      "chosen on test": f"{st_['label'].split(', ', 1)[1]}: {eff(st_, seeds, data)}",
                      "teacher": f"{teacher_test:.2f}"})

    line("Runs 1-3: sample data, 8x4", [42], "8x4", (0.5,), (0.5,), ts["test"], tobs["test"], data="sample")
    line("Run 6: full data, 8x4, 7 seeds", SEEDS7, "8x4", (0.5,), (0.5,), t["test"], tob["test"])
    line("Run 7: alpha scan, 8x4", SEEDS3, "8x4", (b["alpha"]["validation"],), (b["alpha"]["test"],), t["test"], tob["test"])
    line("Run 8: alpha and T, 8x4", SEEDS3, "8x4", b["alpha_T"]["validation"], b["alpha_T"]["test"], t["test"], tob["test"])
    line("Run 9: small net 4x2", SEEDS3, "4x2", b["alpha_T"]["validation"], b["alpha_T"]["test"], t["test"], tob["test"])
    out = pd.DataFrame(lines).set_index("study")
    out.index.name = None
    return out


# --------------------------------------------------------------------------- plots
def _curve(path):
    c = np.load(Path(path) / "curves.npz")
    return efficiency_vs_pt(c["passed"], c["truth_pt_gev"])


def _labeler(settings):
    """Plot labels: the temperature is written only if this plot has a setting with T != 1 (a plot where
    the temperature was checked); otherwise ', T=1' is dropped from every label."""
    show_T = any(s["T"] != 1 for s in settings)
    return lambda s: s["label"] if show_T else re.sub(r", T=1(?![\d.])", "", s["label"])


def _broken(fig, cell, y, label, ratio=(6, 1)):
    """Split one panel into a tall upper part (the networks) and a thin strip below a break that shows
    the baseline (TOB pT cut) as a dashed line at height y. Returns (top, bottom); bottom carries the x axis."""
    sub = cell.subgridspec(2, 1, height_ratios=ratio, hspace=0.05)
    top = fig.add_subplot(sub[0])
    bot = fig.add_subplot(sub[1], sharex=top)
    bot.axhline(y, color="black", ls="--", lw=2)
    bot.text(0.01, 0.78, label, transform=bot.transAxes, fontsize=7, va="center")
    bot.set_ylim(y - 1, y + 1)
    bot.set_yticks([y], [f"{y:.2f}"])
    top.spines["bottom"].set_visible(False)
    bot.spines["top"].set_visible(False)
    top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    kw = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=10, linestyle="none", color="k", mec="k", mew=1, clip_on=False)
    top.plot([0, 1], [0, 0], transform=top.transAxes, **kw)
    bot.plot([0, 1], [1, 1], transform=bot.transAxes, **kw)
    return top, bot


def _baseline_axis(ax, tob_test):
    """Right-hand axis of a test-efficiency panel: the same values as efficiency minus the baseline (TOB pT cut).
    The baseline itself (about 58%) is far below the networks, so it is shown as this axis, not as a line."""
    sec = ax.secondary_yaxis("right", functions=(lambda v: v - tob_test, lambda v: v + tob_test))
    sec.set_ylabel(f"minus baseline (TOB pT cut, {tob_test:.2f}%) [pp]")


def plot_pt(df, settings, seeds=SEEDS3, data="full", title=""):
    """Top: efficiency vs truth pT (mean over seeds) of the baseline (TOB pT cut), the teacher and each setting.
    Middle: each model minus the baseline. Bottom: each model minus the teacher."""
    tdir = TEACHER_FULL if data == "full" else TEACHER_SAMPLE
    fig, (top, mid, bottom) = plt.subplots(3, 1, figsize=(8, 8.5), sharex=True,
                                           gridspec_kw={"height_ratios": [3, 1.5, 1.5]})
    c = np.load(tdir / "curves.npz")
    bx, by, _ = efficiency_vs_pt(c["tob_passed"], c["tob_truth_pt_gev"])
    tx, ty, _ = efficiency_vs_pt(c["passed"], c["truth_pt_gev"])
    by, ty = 100 * by, 100 * ty
    top.plot(bx, by, "s", color="black", ms=3, label=BASELINE)
    top.plot(tx, ty, ":", color="grey", lw=2.5, label=TEACHER)
    if len(tx) == len(bx):
        mid.plot(tx, ty - by, ":", color="grey", lw=2.5, label=TEACHER)
    name = _labeler(settings)
    for s in sorted(settings, key=lambda s: s["alpha"] > 0):
        r = _runs(df, s, seeds, data)
        if r.empty:
            continue
        curves = [_curve(p) for p in r.path]
        x = curves[0][0]
        y = 100 * np.mean([cv[1] for cv in curves], axis=0)
        style = "--" if s["alpha"] == 0 else "-"
        line, = top.plot(x, y, style, lw=1.8, label=f"{name(s)} (mean of {len(r)})")
        if len(x) == len(bx):
            mid.plot(x, y - by, style, color=line.get_color())
        if len(x) == len(tx):
            bottom.plot(x, y - ty, style, color=line.get_color())
    top.set_ylabel("efficiency [%]")
    top.set_ylim(0, 102)
    top.legend(fontsize=7, loc="lower right")
    top.set_title(title or "Test set, 0.5% background-event FPR")
    mid.axhline(0, color="black", lw=1)
    mid.set_ylabel("minus baseline\n(TOB pT cut) [pp]")
    bottom.axhline(0, color="grey", ls=":", lw=2)
    bottom.set_ylabel("minus teacher [pp]")
    bottom.set_xlabel("truth tau pT [GeV]")
    fig.tight_layout()
    plt.show()


def plot_seeds(df, settings, seeds=SEEDS7, data="full"):
    """Validation (left) and test (right) efficiency per seed; one line per seed across the settings.
    Dotted line = teacher; dashed line = baseline (TOB pT cut, test only)."""
    t, tob = load_teacher(full=data == "full")
    fig = plt.figure(figsize=(12, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 2)
    val_ax = fig.add_subplot(gs[0])
    test_ax, test_bot = _broken(fig, gs[1], tob["test"], f"{BASELINE}: {tob['test']:.2f}%")
    name = _labeler(settings)
    labels = [name(s).replace(", ", "\n", 1) for s in settings]
    for ax, col, name in ((val_ax, "val", "Validation"), (test_ax, "test", "Test")):
        table = pd.DataFrame({i: _runs(df, s, seeds, data)[col] for i, s in enumerate(settings)})
        for seed, row in table.iterrows():
            ax.plot(range(len(settings)), row.values, "o-", alpha=0.6, label=f"seed {seed}")
        ax.errorbar(range(len(settings)), table.mean(), table.std() / np.sqrt(len(table)), fmt="D-",
                    color="black", lw=2.5, capsize=5, label="mean ± SE")
        ax.axhline(t[col], color="grey", ls=":", lw=2, label=f"{TEACHER}")
        ax.set_ylabel(f"{name.lower()} efficiency [%]")
        ax.set_title(name)
    for ax in (val_ax, test_bot):
        ax.set_xticks(range(len(settings)))
        ax.set_xticklabels(labels, fontsize=8)
    _baseline_axis(test_ax, tob["test"])
    test_ax.legend(fontsize=7, ncol=2)
    plt.show()


def plot_scan(df, values, key="alpha", fixed=None, seeds=SEEDS3, network="8x4", extra=None):
    """Validation and test efficiency vs alpha (or T), each seed thin and the mean thick, with the
    student α=0 (dashed) and the teacher (dotted). Stars = value chosen on validation / on test.
    extra = more settings to mark as single points, e.g. the best alpha on test at T = 1."""
    fixed = fixed or {}
    t, tob = load_teacher()
    base = _runs(df, S(0, network=network), seeds)
    best, _ = choose(df, values, key, fixed, seeds, network)
    fig = plt.figure(figsize=(12, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 2)
    val_ax = fig.add_subplot(gs[0])
    test_ax, test_bot = _broken(fig, gs[1], tob["test"], f"{BASELINE}: {tob['test']:.2f}%")
    for ax, col, name in ((val_ax, "val", "validation"), (test_ax, "test", "test")):
        table = {}
        for v in values:
            p = {"alpha": fixed.get("alpha", 0), "T": fixed.get("T", 1), key: v}
            table[v] = _runs(df, S(p["alpha"], p["T"], network), seeds)[col]
        table = pd.DataFrame(table)
        for seed, row in table.iterrows():
            ax.plot(table.columns, row.values, "-", color="tab:blue", alpha=0.25)
        ax.plot(table.columns, table.mean(), "o-", color="tab:blue", lw=2.5, label="mean over seeds")
        ax.axhline(base[col].mean(), color="tab:blue", ls="--", label=f"{network} student α=0, mean")
        ax.axhline(t[col], color="grey", ls=":", lw=2, label=TEACHER)
        for which, color, ms in (("validation", "tab:green", 22), ("test", "tab:red", 11)):
            v = best[which]
            ax.plot([v], [table[v].mean()], "*", ms=ms, color=color, label=f"chosen on {which}: {key}={v:g}")
        for s in extra or []:
            r = _runs(df, s, seeds)
            label = s["label"] if key == "T" else _labeler(extra)(s)
            ax.plot([s[key]], [r[col].mean()], "^", ms=9, color="tab:orange", label=label)
        ax.set_ylabel(f"{name} efficiency [%]")
        ax.set_title(name.capitalize())
    val_ax.set_xlabel(key)
    test_bot.set_xlabel(key)
    _baseline_axis(test_ax, tob["test"])
    test_ax.legend(fontsize=7)
    plt.show()


def plot_params(df, settings_by_net, seeds=SEEDS3):
    """Test efficiency vs number of parameters for each setting (mean ± std over seeds) and the teacher."""
    t, tob = load_teacher()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    by_label = {}
    name = _labeler(settings_by_net)
    for s in settings_by_net:
        r = _runs(df, s, seeds)
        if r.empty:
            continue
        key = name(s).split(", ", 1)[1].split("  [")[0]
        by_label.setdefault(key, []).append((r.params.iloc[0], r.test.mean(), r.test.std()))
    for k, (key, pts) in enumerate(by_label.items()):
        pts = sorted(pts)
        shift = 1 + 0.03 * (k - (len(by_label) - 1) / 2)
        ax.errorbar([p[0] * shift for p in pts], [p[1] for p in pts], [p[2] for p in pts],
                    fmt="o-", capsize=4, lw=1.8, label=key)
    ax.plot([t["params"]], [t["test"]], "*", ms=16, color="tab:red", label=TEACHER)
    ax.set_xscale("log")
    ticks = sorted({p[0] for pts in by_label.values() for p in pts} | {t["params"]})
    ax.set_xticks(ticks)
    ax.minorticks_off()
    ax.set_xticklabels([f"{n:,}" for n in ticks])
    ax.set_xlabel("number of parameters (log scale)")
    ax.set_ylabel("test efficiency [%]")
    ax.set_title(f"Test efficiency vs network size (mean ± std over seeds); baseline (TOB pT cut): {tob['test']:.2f}%",
                 fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()


# --------------------------------------------------------------------------- net-size sweep
NETS = ["4x2", "8x4", "12x6", "16x8", "24x12"]   # 4x2 from small_net/ (Run 9 + alpha 1), 8x4 from Runs 6-7, the others from net_size_sweep/
NET_ALPHAS = [0.5, 0.75, 1.0]                    # distillation alphas trained for every network (T = 1)


def finished(df, network, alphas=NET_ALPHAS, seeds=SEEDS3):
    """True if the student α=0 and every alpha have all seeds for this network."""
    return all(len(_runs(df, S(a, network=network), seeds)) == len(seeds) for a in [0.0] + list(alphas))


def net_choices(df, networks=NETS, alphas=NET_ALPHAS, seeds=SEEDS3):
    """For each network: student α=0, the network trained alone like the teacher (if trained), and the alpha
    chosen on validation and on test (from THAT network's runs) with its test efficiency, its gain vs the
    student α=0 (paired) and the share of the teacher - student α=0 gap it closes."""
    t, tob = load_teacher()
    rows = []
    for net in networks:
        if not finished(df, net, alphas, seeds):
            continue
        best, _ = choose(df, alphas, seeds=seeds, network=net)
        base = _runs(df, S(0, network=net), seeds)
        alone = _runs(df, S(0, network=net, recipe="teacher"), seeds)
        row = {"network": net, "params": int(base.params.iloc[0]),
               "student": base.test.mean(), "student std": base.test.std(),
               "alone": alone.test.mean() if len(alone) else np.nan,
               "alone std": alone.test.std() if len(alone) > 1 else np.nan,
               "alone se": _se(alone.test) if len(alone) else np.nan,
               "teacher - student": t["test"] - base.test.mean()}
        for which in ("validation", "test"):
            a = best[which]
            r = _runs(df, S(a, network=net), seeds)
            m, se, npos, n = _gain(r, base, "test")
            row.update({f"{which}: alpha": a, f"{which}: test": r.test.mean(), f"{which}: std": r.test.std(),
                        f"{which}: se": _se(r.test), f"{which}: gain": m, f"{which}: gain se": se,
                        f"{which}: seeds > 0": f"{npos}/{n}",
                        f"{which}: gap closed": 100 * m / row["teacher - student"]})
        rows.append(row)
    return pd.DataFrame(rows).set_index("network")


def net_choice_table(df, networks=NETS, alphas=NET_ALPHAS, seeds=SEEDS3):
    """Per network (test set): baseline, teacher, student α=0 and both alpha choices, each also as
    the difference to the baseline and to the teacher; gain vs student α=0 (± SE) and gap closed."""
    c = net_choices(df, networks, alphas, seeds)
    t, tob = load_teacher()
    out = pd.DataFrame(index=c.index)
    out[("", "params")] = c.params.map("{:,}".format)
    out[("", f"{BASELINE} [%]")] = f"{tob['test']:.2f}"
    out[("", "teacher [%]")] = f"{t['test']:.2f}"
    out[("student α=0", "test [%]")] = c.student.map("{:.2f}".format)
    out[("student α=0", "vs baseline [pp]")] = (c.student - tob["test"]).map("{:+.2f}".format)
    out[("student α=0", "vs teacher [pp]")] = (c.student - t["test"]).map("{:+.2f}".format)
    for which, name in (("validation", "α chosen on validation"), ("test", "α chosen on test (reference)")):
        out[(name, "α")] = c[f"{which}: alpha"].map("{:g}".format)
        out[(name, "test [%]")] = c[f"{which}: test"].map("{:.2f}".format)
        out[(name, "vs baseline [pp]")] = (c[f"{which}: test"] - tob["test"]).map("{:+.2f}".format)
        out[(name, "vs teacher [pp]")] = (c[f"{which}: test"] - t["test"]).map("{:+.2f}".format)
        out[(name, "gain vs student α=0 [pp]")] = [_pm(m, s, sign=True)
                                                   for m, s in zip(c[f"{which}: gain"], c[f"{which}: gain se"])]
        out[(name, "seeds > 0")] = c[f"{which}: seeds > 0"]
        out[(name, "gap closed")] = c[f"{which}: gap closed"].map("{:.0f}%".format)
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    out.index.name = None
    return out


def alone_vs_distilled_table(df, networks=("16x8", "24x12"), alphas=NET_ALPHAS, seeds=SEEDS3):
    """For networks also trained alone like the teacher: every model of that size vs the baseline, the teacher,
    the network trained alone like the teacher, and the student α=0. Differences between models are
    mean ± standard error (the two SEs combined, because the batch sizes differ)."""
    t, tob = load_teacher()
    rows = []
    for net in networks:
        best, _ = choose(df, alphas, seeds=seeds, network=net)
        alone = _runs(df, S(0, network=net, recipe="teacher"), seeds)
        student = _runs(df, S(0, network=net), seeds)
        models = [("trained alone like the teacher (batch 1024)", alone),
                  ("student α=0 (trained alone, batch 256)", student),
                  (f"distilled, α={best['validation']:g} (chosen on validation)", _runs(df, S(best["validation"], network=net), seeds)),
                  (f"distilled, α={best['test']:g} (chosen on test, reference)", _runs(df, S(best["test"], network=net), seeds))]
        for name, r in models:
            if r.empty:
                rows.append({("", "network"): net, ("", "model"): name, ("Test", "efficiency [%]"): "not trained"})
                continue
            row = {("", "network"): net, ("", "model"): name, ("", "seeds"): str(len(r)),
                   ("Test", "efficiency [%]"): _pm(r.test.mean(), r.test.std()),
                   ("Test", "vs baseline [pp]"): f"{r.test.mean() - tob['test']:+.2f}",
                   ("Test", "vs teacher [pp]"): _pm(r.test.mean() - t["test"], _se(r.test), sign=True)}
            for ref_name, ref in (("vs alone like teacher [pp]", alone), ("vs student α=0 [pp]", student)):
                if ref is r or ref.empty:
                    continue
                d = r.test.mean() - ref.test.mean()
                row[("Test", ref_name)] = _pm(d, np.hypot(_se(r.test), _se(ref.test)), sign=True)
            rows.append(row)
    out = pd.DataFrame(rows)
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    cols = [("", "network"), ("", "model"), ("", "seeds"), ("Test", "efficiency [%]"), ("Test", "vs baseline [pp]"),
            ("Test", "vs teacher [pp]"), ("Test", "vs alone like teacher [pp]"), ("Test", "vs student α=0 [pp]")]
    return out[[c for c in cols if c in out.columns]].fillna("–").set_index([("", "network"), ("", "model")]) \
        .rename_axis(["network", "model"])


def plot_net_sweep(df, networks=NETS, alphas=NET_ALPHAS, seeds=SEEDS3):
    """Left: test efficiency minus the baseline (TOB pT cut) vs number of parameters; the right axis shows the
    efficiency itself. Right: test efficiency minus the teacher (0 = as good as the teacher).
    Models: student α=0, both alpha choices and the teacher. Error bars = std over seeds.
    (The networks trained alone like the teacher are only in alone_vs_distilled_table.)"""
    c = net_choices(df, networks, alphas, seeds)
    t, tob = load_teacher()
    x = c.params.values
    fig = plt.figure(figsize=(13.5, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 2)
    left, left_bot = _broken(fig, gs[0], 0.0, f"{BASELINE}: {tob['test']:.2f}% (= 0)")
    right = fig.add_subplot(gs[1])
    series = [("student α=0", c.student, c["student std"], "o--", "tab:blue", 1.0, x),
              ("α chosen on validation", c["validation: test"], c["validation: std"], "s-", "tab:green", 1.025, x),
              ("α chosen on test (reference)", c["test: test"], c["test: std"], "s-", "tab:red", 1.05, x)]
    for ax, ref, ref_name in ((left, tob["test"], "baseline"), (right, t["test"], "teacher")):
        for label, y, err, fmt, color, shift, xs in series:
            ax.errorbar(xs * shift, y - ref, err, fmt=fmt, capsize=4, color=color, ms=7, label=label)
        ax.plot([t["params"]], [t["test"] - ref], "*", ms=16, color="black", label=TEACHER)
    for which, color, shift, dy in (("validation", "tab:green", 1.025, 6), ("test", "tab:red", 1.05, -11)):
        for xi, yi, a in zip(x * shift, c[f"{which}: test"] - tob["test"], c[f"{which}: alpha"]):
            left.annotate(f"α={a:g}", (xi, yi), textcoords="offset points", xytext=(5, dy), fontsize=7, color=color)
    right.axhline(0, color="black", ls=":", lw=1.5)
    sec = left.secondary_yaxis("right", functions=(lambda v: v + tob["test"], lambda v: v - tob["test"]))
    sec.set_ylabel("test efficiency [%]")
    ticks = list(x) + [t["params"]]
    labels = [f"{n}\n{p:,}" for n, p in zip(c.index, x)] + [f"32x16\n{t['params']:,}"]
    for ax in (left, left_bot, right):
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.minorticks_off()
    for ax in (left_bot, right):
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel("network, number of parameters (log scale)")
    left.legend(fontsize=7)
    right.legend(fontsize=7)
    left.set_ylabel(f"minus baseline (TOB pT cut, {tob['test']:.2f}%) [pp]")
    left.set_title("Improvement over the baseline (TOB pT cut)")
    right.set_ylabel(f"minus teacher ({t['test']:.2f}%) [pp]")
    right.set_title("Difference to the teacher (0 = as good as the teacher)")
    plt.show()


def plot_net_efficiency(df, networks=NETS, alphas=NET_ALPHAS, seeds=SEEDS3, save=None):
    """Test efficiency [%] vs network (number of parameters, log scale), one curve per model: student α=0,
    α chosen on validation, α chosen on test; the teacher
    as a star and a dotted line; the baseline (TOB pT cut) as a dashed line below the axis break.
    Error bars = std over seeds; the alpha chosen for each network is written next to its point.
    save = optional file name to also write the figure to (e.g. for the README)."""
    c = net_choices(df, networks, alphas, seeds)
    t, tob = load_teacher()
    x = c.params.values
    fig = plt.figure(figsize=(9, 5.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 1)
    ax, bot = _broken(fig, gs[0], tob["test"], f"{BASELINE}: {tob['test']:.2f}%")
    series = [("student α=0", c.student, c["student std"], "o--", "tab:blue", 1.0, x),
              ("α chosen on validation", c["validation: test"], c["validation: std"], "s-", "tab:green", 1.025, x),
              ("α chosen on test (reference)", c["test: test"], c["test: std"], "s-", "tab:red", 1.05, x)]
    for label, y, err, fmt, color, shift, xs in series:
        ax.errorbar(xs * shift, y, err, fmt=fmt, capsize=4, color=color, ms=7, lw=1.8, label=label)
    ax.axhline(t["test"], color="grey", ls=":", lw=2)
    ax.plot([t["params"]], [t["test"]], "*", ms=18, color="black", label=f"{TEACHER} ({t['test']:.2f}%)")
    for which, color, shift, dy in (("validation", "tab:green", 1.025, 7), ("test", "tab:red", 1.05, -12)):
        for xi, yi, a in zip(x * shift, c[f"{which}: test"], c[f"{which}: alpha"]):
            ax.annotate(f"α={a:g}", (xi, yi), textcoords="offset points", xytext=(5, dy), fontsize=7, color=color)
    ticks = list(x) + [t["params"]]
    labels = [f"{n}\n{p:,}" for n, p in zip(c.index, x)] + [f"32x16\n{t['params']:,}"]
    for a in (ax, bot):
        a.set_xscale("log")
        a.set_xticks(ticks)
        a.minorticks_off()
    bot.set_xticklabels(labels, fontsize=8)
    bot.set_xlabel("network, number of parameters (log scale)")
    ax.set_ylabel("test efficiency [%]")
    _baseline_axis(ax, tob["test"])
    ax.set_title("Test efficiency vs network (mean ± std over seeds)")
    ax.legend(fontsize=8, loc="lower right")
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150)
    plt.show()


def plot_net_gain(df, ref="baseline", networks=NETS, alphas=NET_ALPHAS, seeds=SEEDS3, save=None):
    """Test gain over a reference vs network (number of parameters, log scale): student α=0, and the distilled
    student with α chosen on validation and on test. Error bars = standard error over seeds.
    ref = "baseline": minus the TOB pT cut; the baseline (0) is the dashed line below the axis break and the
                      grey line is teacher minus baseline.
    ref = "teacher":  minus the teacher; the grey line at 0 = as good as the teacher.
    ref = "student":  minus the student α=0 of the same network and seed (paired) = the gain from distillation;
                      the blue line at 0 is the student α=0 and the grey line is teacher minus student α=0.
    The alpha chosen for each network is written next to its point.
    save = optional file name to also write the figure to."""
    if ref not in ("baseline", "teacher", "student"):
        raise ValueError(f"ref must be 'baseline', 'teacher' or 'student', not {ref!r}")
    c = net_choices(df, networks, alphas, seeds)
    t, tob = load_teacher()
    x = c.params.values
    ticks = list(x) + [t["params"]]
    fig = plt.figure(figsize=(9, 5.8), constrained_layout=True)
    cell = fig.add_gridspec(1, 1)[0]
    if ref == "baseline":
        zero, name, unit = tob["test"], "baseline (TOB pT cut)", f", {tob['test']:.2f}% [pp]"
        ax, bot = _broken(fig, cell, 0.0, f"{BASELINE}: {zero:.2f}% (= 0)")
        axes = (ax, bot)
        teacher_label = f"teacher − baseline ({t['test'] - zero:+.2f} pp)"
    else:
        ax = bot = fig.add_subplot(cell)
        axes = (ax,)
        if ref == "teacher":
            zero, name, unit = t["test"], "teacher (32x16)", f", {t['test']:.2f}% [pp]"
            teacher_label = f"{TEACHER} ({zero:.2f}% = 0)"
        else:
            zero, name, unit = c.student, "student α=0", ", same seed [pp]"   # one reference per network
            teacher_label = "teacher − student α=0 (gain needed to reach the teacher)"
    if ref == "student":
        diff = (t["test"] - zero).values
        ax.plot(x, diff, "o:", color="grey", ms=7, lw=2, label=teacher_label)
        ax.axhline(0, color="tab:blue", ls="--", lw=1.8, label="student α=0 (= 0)")
    else:
        diff = np.full(len(x), t["test"] - zero)
        ax.plot(ticks, [t["test"] - zero] * len(ticks), "o:", color="grey", ms=7, lw=2, label=teacher_label)
        student_se = [_se(_runs(df, S(0, network=n), seeds).test) for n in c.index]
        ax.errorbar(x, c.student - zero, student_se, fmt="o--", capsize=4, color="tab:blue", ms=7, lw=1.8,
                    label="student α=0: gain ± SE")
    for which, label, color, shift, dx, dy, ha in (
            ("validation", "α chosen on validation: gain ± SE", "tab:green", 1.025, -6, 6, "right"),
            ("test", "α chosen on test (reference): gain ± SE", "tab:red", 1.05, 6, -12, "left")):
        gain = c[f"{which}: test"] - zero
        err = c[f"{which}: gain se" if ref == "student" else f"{which}: se"]     # paired SE vs the student α=0
        ax.errorbar(x * shift, gain, err, fmt="s-", capsize=4, color=color, ms=7, lw=1.8,
                    label=label)
        for xi, yi, a, d in zip(x * shift, gain, c[f"{which}: alpha"], diff):
            off = -14 if d - yi < 0.1 else dy          # next to the teacher line: write below the point
            ax.annotate(f"α={a:g}", (xi, yi), textcoords="offset points", xytext=(dx, off), ha=ha,
                        fontsize=7, color=color)
    for a in axes:
        a.set_xscale("log")
        a.set_xticks(ticks)
        a.minorticks_off()
        a.set_xlim(x[0] * 0.9, t["params"] * 1.05)
    bot.set_xticklabels([f"{n}\n{p:,}" for n, p in zip(c.index, x)] + [f"32x16\n{t['params']:,}"], fontsize=8)
    bot.set_xlabel("network, number of parameters (log scale)")
    ax.set_ylabel(f"test gain vs {name}{unit}")
    ax.set_title(f"Test gain vs {name}, by network size")
    ax.legend(fontsize=8, loc="upper right" if ref == "student" else "lower right")
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150)
    plt.show()


def best_net(df, networks=NETS, alphas=NET_ALPHAS, seeds=SEEDS3):
    """Which network gains most from distillation (largest test gain vs its student α=0), for each way of
    choosing alpha. A gain counts as significant only if it is more than 2 standard errors above zero."""
    c = net_choices(df, networks, alphas, seeds)
    for which in ("validation", "test"):
        net = c[f"{which}: gain"].idxmax()
        r = c.loc[net]
        g, se = r[f"{which}: gain"], r[f"{which}: gain se"]
        sig = "significant (> 2 SE)" if g > 2 * se else "NOT significant (< 2 SE)"
        print(f"alpha chosen on {which:10s}: best network {net} ({int(r.params):,} par.), alpha={r[f'{which}: alpha']:g}, "
              f"gain vs student α=0 {g:+.2f} ± {se:.2f} pp, {r[f'{which}: seeds > 0']} seeds > 0, "
              f"closes {r[f'{which}: gap closed']:.0f}% of the gap to the teacher -> {sig}")
    missing = [n for n in networks if n not in c.index]
    if missing:
        print(f"\nNot finished yet (not included): {', '.join(missing)}")
