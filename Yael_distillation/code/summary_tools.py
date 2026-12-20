"""
Tables and plots for the summary notebook (Yael_tests/Distillation_summary.ipynb).

Reads only the SAVED results (metrics.json and curves.npz of every run) - nothing is trained here.

    runs/                      sample data, seed 42 (Runs 1-3)
    run_full_data/teacher_mlp  full-data teacher (Run 5)
    run_full_data/seed_sweep   8x4, alpha 0 and 0.5, 7 seeds (Run 6)
    run_full_data/alpha_sweep  8x4, alpha 0.25 / 0.75 / 1 (Run 7)
    run_full_data/temp_sweep   8x4, alpha 0.75, T 2 / 4 (Run 8)
    run_full_data/small_net    4x2 (Run 9)

Conventions
    efficiency  = test (or validation) tau efficiency at 0.5% background-event FPR, in %
    validation  = validation efficiency at the best epoch (the epoch whose weights are kept)
    gain        = paired gain: setting minus baseline (alpha = 0) of the same network and seed, in pp
    +- (gain)   = standard error over the seeds (std / sqrt(n))
    +- (eff.)   = std over the seeds
"""
import json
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

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", None)


# --------------------------------------------------------------------------- loading
def _row(metrics_file):
    m = json.loads(metrics_file.read_text())
    best = next(h for h in m["history"] if h["epoch"] == m["best_epoch"])
    row = {
        "data": "sample" if "sample" in str(m.get("data_dir", "")) else "full",
        "network": "x".join(map(str, m["hidden_layers"])) if m.get("hidden_layers") else m.get("model"),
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
    d = TEACHER_FULL if full else TEACHER_SAMPLE
    row = _row(d / "metrics.json")
    row["network"] = "teacher 32x16"
    tob = json.loads((d / "tob_baseline.json").read_text())
    tob_row = {"test": 100 * tob["test_global_efficiency"], "fpr": 100 * tob["test_achieved_fpr"],
               **{r: 100 * tob["test_regions"][r] for r in REGIONS}}
    return row, tob_row


# --------------------------------------------------------------------------- settings
def S(alpha, T=1.0, network="8x4", tag=""):
    """One training setting; tag is a short note shown in the tables, e.g. 'best on validation'."""
    alpha, T = float(alpha), float(T) if alpha else 1.0
    name = f"{network}, " + ("baseline (alpha=0)" if alpha == 0 else f"alpha={alpha:g}, T={T:g}")
    return {"alpha": alpha, "T": T, "network": network, "label": name + (f"  [{tag}]" if tag else "")}


def _runs(df, s, seeds, data="full"):
    sel = df[(df.data == data) & (df.network == s["network"]) & (df.alpha == s["alpha"])
             & (df["T"] == s["T"]) & (df.seed.isin(seeds))]
    return sel.drop_duplicates("seed").set_index("seed").sort_index()


def _pm(mean, err, digits=2, sign=False):
    f = f"{{:{'+' if sign else ''}.{digits}f}}"
    return f"{f.format(mean)} ± {err:.{digits}f}"


def _gain(a, b, col):
    common = a.index.intersection(b.index)
    d = a.loc[common, col] - b.loc[common, col]
    n = len(d)
    se = d.std() / np.sqrt(n) if n > 1 else np.nan
    return d.mean(), se, int((d > 0).sum()), n


# --------------------------------------------------------------------------- tables
def compare_table(df, settings, seeds=SEEDS3, data="full", teacher=True):
    """Validation and test efficiency (mean ± std over seeds) and paired gain vs the baseline
    of the same network (± standard error). The teacher (one run) is the first row."""
    rows = []
    if teacher:
        t, tob = load_teacher(full=data == "full")
        rows.append({("", "setting"): "Teacher 32x16 (1 run)", ("", "params"): f"{t['params']:,}", ("", "seeds"): "1",
                     ("Validation", "efficiency [%]"): f"{t['val']:.2f}", ("Test", "efficiency [%]"): f"{t['test']:.2f}"})
        rows.append({("", "setting"): "TOB pT cut (no network)", ("", "params"): "–", ("", "seeds"): "–",
                     ("Validation", "efficiency [%]"): "–", ("Test", "efficiency [%]"): f"{tob['test']:.2f}"})
    for s in settings:
        r = _runs(df, s, seeds, data)
        if r.empty:
            rows.append({("", "setting"): s["label"], ("Test", "efficiency [%]"): "not trained"})
            continue
        base = _runs(df, S(0, network=s["network"]), seeds, data)
        row = {("", "setting"): s["label"], ("", "params"): f"{int(r.params.iloc[0]):,}",
               ("", "seeds"): str(len(r))}
        for part, col in (("Validation", "val"), ("Test", "test")):
            row[(part, "efficiency [%]")] = (_pm(r[col].mean(), r[col].std()) if len(r) > 1
                                             else f"{r[col].iloc[0]:.2f}")
            if s["alpha"] > 0:
                m, se, npos, n = _gain(r, base, col)
                row[(part, "gain vs baseline [pp]")] = (_pm(m, se, sign=True) if n > 1 else f"{m:+.2f}")
                row[(part, "seeds with gain > 0")] = f"{npos}/{n}"
        rows.append(row)
    out = pd.DataFrame(rows)
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    order = [c for c in [("", "setting"), ("", "params"), ("", "seeds"),
                         ("Validation", "efficiency [%]"), ("Validation", "gain vs baseline [pp]"),
                         ("Validation", "seeds with gain > 0"),
                         ("Test", "efficiency [%]"), ("Test", "gain vs baseline [pp]"),
                         ("Test", "seeds with gain > 0")] if c in out.columns]
    out = out[order].fillna("–").set_index(("", "setting"))
    out.index.name = None
    return out


def region_table(df, settings, seeds=SEEDS3, data="full"):
    """Test efficiency per truth-pT region: baseline and teacher in %, distilled settings as paired gain in pp."""
    t, tob = load_teacher(full=data == "full")
    rows = {"Teacher 32x16 [%]": {r: f"{t[r]:.2f}" for r in REGIONS},
            "TOB pT cut [%]": {r: f"{tob[r]:.2f}" for r in REGIONS}}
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
                vals[g] = (_pm(m, se, sign=True) + f" ({npos}/{n})") if n > 1 else f"{m:+.2f}"
            rows[s["label"] + " gain [pp]"] = vals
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
        alpha:  alpha scan at T = 1 (Run 7)
        alpha_T: every trained (alpha, T) of the 8x4 with all seeds (Runs 7-8)"""
    a, _ = choose(df, [0.25, 0.5, 0.75, 1.0], seeds=seeds)
    combos = (df[(df.data == "full") & (df.network == "8x4") & (df.alpha > 0) & df.seed.isin(seeds)]
              .groupby(["alpha", "T"]).agg(n=("seed", "nunique"), val=("val", "mean"), test=("test", "mean")))
    combos = combos[combos.n == len(seeds)]
    return {"alpha": {k: float(v) for k, v in a.items()},
            "alpha_T": {"validation": tuple(map(float, combos.val.idxmax())),
                        "test": tuple(map(float, combos.test.idxmax()))}}


def scan_settings(df, values, key="alpha", fixed=None, seeds=SEEDS3, network="8x4"):
    """Baseline + one setting per value of alpha (or T), tagged with the choice made on validation/test."""
    fixed = fixed or {}
    best, _ = choose(df, values, key, fixed, seeds, network)
    out = [S(0, network=network)]
    for v in values:
        p = {"alpha": fixed.get("alpha", 0), "T": fixed.get("T", 1), key: v}
        tags = [f"chosen on {w}" for w in ("validation", "test") if best[w] == v]
        out.append(S(p["alpha"], p["T"], network, " + ".join(tags)))
    return out


def summary_table(df):
    """One line per study (test efficiency, %): baseline, setting chosen on validation, setting chosen
    on test (gain vs baseline in brackets) and teacher."""
    t, _ = load_teacher()
    ts, _ = load_teacher(full=False)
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

    def line(study, seeds, net, val, test, teacher_test, data="full"):
        sv, st_ = S(*val, network=net), S(*test, network=net)
        lines.append({"study": study, "seeds": len(seeds), "baseline": eff(S(0, network=net), seeds, data),
                      "chosen on validation": f"{sv['label'].split(', ', 1)[1]}: {eff(sv, seeds, data)}",
                      "chosen on test": f"{st_['label'].split(', ', 1)[1]}: {eff(st_, seeds, data)}",
                      "teacher": f"{teacher_test:.2f}"})

    line("Runs 1-3: sample data", [42], "8x4", (0.5,), (0.5,), ts["test"], data="sample")
    line("Run 6: full data, 7 seeds", SEEDS7, "8x4", (0.5,), (0.5,), t["test"])
    line("Run 7: alpha scan", SEEDS3, "8x4", (b["alpha"]["validation"],), (b["alpha"]["test"],), t["test"])
    line("Run 8: alpha and T", SEEDS3, "8x4", b["alpha_T"]["validation"], b["alpha_T"]["test"], t["test"])
    line("Run 9: small net 4x2", SEEDS3, "4x2", b["alpha_T"]["validation"], b["alpha_T"]["test"], t["test"])
    out = pd.DataFrame(lines).set_index("study")
    out.index.name = None
    return out


# --------------------------------------------------------------------------- plots
def _curve(path):
    c = np.load(Path(path) / "curves.npz")
    return efficiency_vs_pt(c["passed"], c["truth_pt_gev"])


def plot_pt(df, settings, seeds=SEEDS3, data="full", title=""):
    """Efficiency vs truth pT (mean over seeds), teacher and TOB pT cut; lower panel: each setting minus
    the baseline of the same network."""
    tdir = TEACHER_FULL if data == "full" else TEACHER_SAMPLE
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]})
    c = np.load(tdir / "curves.npz")
    x, y, e = efficiency_vs_pt(c["tob_passed"], c["tob_truth_pt_gev"])
    top.plot(x, 100 * y, "s", color="black", ms=3, label="TOB pT cut")
    x, y, e = efficiency_vs_pt(c["passed"], c["truth_pt_gev"])
    top.plot(x, 100 * y, ":", color="grey", lw=2.5, label="teacher 32x16")
    base_curves = {}
    for k, s in enumerate(sorted(settings, key=lambda s: s["alpha"] > 0)):
        r = _runs(df, s, seeds, data)
        if r.empty:
            continue
        curves = [_curve(p) for p in r.path]
        x = curves[0][0]
        y = 100 * np.mean([cv[1] for cv in curves], axis=0)
        style = "--" if s["alpha"] == 0 else "-"
        line, = top.plot(x, y, style, lw=1.8, label=f"{s['label']} (mean of {len(r)})")
        if s["alpha"] == 0:
            base_curves[s["network"]] = y
        elif s["network"] in base_curves:
            bottom.plot(x, y - base_curves[s["network"]], style, color=line.get_color())
    if base_curves:                                   # where the teacher is better than the baseline
        net, by = next(iter(base_curves.items()))
        tx, ty, _ = efficiency_vs_pt(c["passed"], c["truth_pt_gev"])
        if len(tx) == len(by):
            bottom.plot(tx, 100 * ty - by, ":", color="grey", lw=2.5, label=f"teacher minus {net} baseline")
            bottom.legend(fontsize=7, loc="upper right")
    top.set_ylabel("efficiency [%]")
    top.set_ylim(0, 102)
    top.legend(fontsize=7, loc="lower right")
    top.set_title(title or "Test set, 0.5% background-event FPR")
    bottom.axhline(0, color="black", lw=1)
    bottom.set_ylabel("minus baseline [pp]")
    bottom.set_xlabel("truth tau pT [GeV]")
    fig.tight_layout()
    plt.show()


def plot_seeds(df, settings, seeds=SEEDS7, data="full"):
    """Validation (left) and test (right) efficiency per seed; one line per seed across the settings.
    Dotted line = teacher."""
    t, _ = load_teacher(full=data == "full")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    labels = [s["label"].replace(", ", "\n", 1) for s in settings]
    for ax, col, name in ((axes[0], "val", "Validation"), (axes[1], "test", "Test")):
        table = pd.DataFrame({i: _runs(df, s, seeds, data)[col] for i, s in enumerate(settings)})
        for seed, row in table.iterrows():
            ax.plot(range(len(settings)), row.values, "o-", alpha=0.6, label=f"seed {seed}")
        ax.errorbar(range(len(settings)), table.mean(), table.std() / np.sqrt(len(table)), fmt="D-",
                    color="black", lw=2.5, capsize=5, label="mean ± SE")
        ax.axhline(t[col], color="grey", ls=":", lw=2, label="teacher")
        ax.set_xticks(range(len(settings)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(f"{name.lower()} efficiency [%]")
        ax.set_title(name)
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    plt.show()


def plot_scan(df, values, key="alpha", fixed=None, seeds=SEEDS3, network="8x4", extra=None):
    """Validation and test efficiency vs alpha (or T), each seed thin and the mean thick, with the
    baseline (dashed) and teacher (dotted). Stars = value chosen on validation / on test.
    extra = more settings to mark as single points, e.g. the best alpha on test at T = 1."""
    fixed = fixed or {}
    t, _ = load_teacher()
    base = _runs(df, S(0, network=network), seeds)
    best, _ = choose(df, values, key, fixed, seeds, network)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, col, name in ((axes[0], "val", "validation"), (axes[1], "test", "test")):
        table = {}
        for v in values:
            p = {"alpha": fixed.get("alpha", 0), "T": fixed.get("T", 1), key: v}
            table[v] = _runs(df, S(p["alpha"], p["T"], network), seeds)[col]
        table = pd.DataFrame(table)
        for seed, row in table.iterrows():
            ax.plot(table.columns, row.values, "-", color="tab:blue", alpha=0.25)
        ax.plot(table.columns, table.mean(), "o-", color="tab:blue", lw=2.5, label="mean over seeds")
        ax.axhline(base[col].mean(), color="tab:blue", ls="--", label="baseline (alpha=0), mean")
        ax.axhline(t[col], color="grey", ls=":", lw=2, label="teacher")
        for which, color, ms in (("validation", "tab:green", 22), ("test", "tab:red", 11)):
            v = best[which]
            ax.plot([v], [table[v].mean()], "*", ms=ms, color=color, label=f"chosen on {which}: {key}={v:g}")
        for s in extra or []:
            r = _runs(df, s, seeds)
            ax.plot([s[key]], [r[col].mean()], "^", ms=9, color="tab:orange", label=s["label"])
        ax.set_xlabel(key)
        ax.set_ylabel(f"{name} efficiency [%]")
        ax.set_title(name.capitalize())
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    plt.show()


def plot_params(df, settings_by_net, seeds=SEEDS3):
    """Test efficiency vs number of parameters for each setting (mean ± std over seeds) and the teacher."""
    t, _ = load_teacher()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    by_label = {}
    for s in settings_by_net:
        r = _runs(df, s, seeds)
        if r.empty:
            continue
        key = "baseline (alpha=0)" if s["alpha"] == 0 else f"alpha={s['alpha']:g}, T={s['T']:g}"
        by_label.setdefault(key, []).append((r.params.iloc[0], r.test.mean(), r.test.std()))
    for k, (key, pts) in enumerate(by_label.items()):
        pts = sorted(pts)
        shift = 1 + 0.03 * (k - (len(by_label) - 1) / 2)
        ax.errorbar([p[0] * shift for p in pts], [p[1] for p in pts], [p[2] for p in pts],
                    fmt="o-", capsize=4, lw=1.8, label=key)
    ax.plot([t["params"]], [t["test"]], "*", ms=16, color="tab:red", label="teacher 32x16")
    ax.set_xscale("log")
    ticks = sorted({p[0] for pts in by_label.values() for p in pts} | {t["params"]})
    ax.set_xticks(ticks)
    ax.minorticks_off()
    ax.set_xticklabels([f"{n:,}" for n in ticks])
    ax.set_xlabel("number of parameters (log scale): 4x2, 8x4, teacher")
    ax.set_ylabel("test efficiency [%]")
    ax.set_title("Test efficiency vs network size (mean ± std over seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()


# --------------------------------------------------------------------------- net-size sweep
NETS = ["4x2", "8x4", "12x6", "16x8", "24x12"]   # 4x2 from small_net/ (Run 9 + alpha 1), 8x4 from Runs 6-7, the others from net_size_sweep/
NET_ALPHAS = [0.5, 0.75, 1.0]                 # distillation alphas trained for every network (T = 1)


def finished(df, network, alphas=NET_ALPHAS, seeds=SEEDS3):
    """True if the baseline and every alpha have all seeds for this network."""
    return all(len(_runs(df, S(a, network=network), seeds)) == len(seeds) for a in [0.0] + list(alphas))


def net_choices(df, networks=NETS, alphas=NET_ALPHAS, seeds=SEEDS3):
    """For each network: baseline, alpha chosen on validation and on test (from THAT network's runs),
    their test efficiency, paired test gain and the fraction of the teacher-baseline gap they close."""
    t, _ = load_teacher()
    rows = []
    for net in networks:
        if not finished(df, net, alphas, seeds):
            continue
        best, _ = choose(df, alphas, seeds=seeds, network=net)
        base = _runs(df, S(0, network=net), seeds)
        row = {"network": net, "params": int(base.params.iloc[0]), "baseline": base.test.mean(),
               "teacher - baseline": t["test"] - base.test.mean()}
        for which in ("validation", "test"):
            a = best[which]
            r = _runs(df, S(a, network=net), seeds)
            m, se, npos, n = _gain(r, base, "test")
            row.update({f"{which}: alpha": a, f"{which}: test": r.test.mean(), f"{which}: gain": m,
                        f"{which}: se": se, f"{which}: seeds > 0": f"{npos}/{n}",
                        f"{which}: gap closed": 100 * m / row["teacher - baseline"]})
        rows.append(row)
    return pd.DataFrame(rows).set_index("network")


def net_choice_table(df, networks=NETS, alphas=NET_ALPHAS, seeds=SEEDS3):
    """net_choices() formatted: test efficiency in %, gain in pp (± SE), gap closed in %."""
    c = net_choices(df, networks, alphas, seeds)
    t, _ = load_teacher()
    out = pd.DataFrame(index=c.index)
    out[("", "params")] = c.params.map("{:,}".format)
    out[("", "baseline [%]")] = c.baseline.map("{:.2f}".format)
    out[("", "teacher [%]")] = f"{t['test']:.2f}"
    out[("", "teacher - baseline [pp]")] = c["teacher - baseline"].map("{:+.2f}".format)
    for which, name in (("validation", "alpha chosen on validation"), ("test", "alpha chosen on test (reference)")):
        out[(name, "alpha")] = c[f"{which}: alpha"].map("{:g}".format)
        out[(name, "test [%]")] = c[f"{which}: test"].map("{:.2f}".format)
        out[(name, "gain [pp]")] = [_pm(m, s, sign=True) for m, s in zip(c[f"{which}: gain"], c[f"{which}: se"])]
        out[(name, "seeds > 0")] = c[f"{which}: seeds > 0"]
        out[(name, "gap closed")] = c[f"{which}: gap closed"].map("{:.0f}%".format)
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    out.index.name = None
    return out


def plot_net_sweep(df, networks=NETS, alphas=NET_ALPHAS, seeds=SEEDS3):
    """Left: test efficiency vs parameters (baseline, both alpha choices, teacher).
    Right: paired test gain vs parameters, and the teacher - baseline gap (the most there is to gain)."""
    c = net_choices(df, networks, alphas, seeds)
    t, _ = load_teacher()
    x = c.params.values
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6))
    stds = {net: _runs(df, S(0, network=net), seeds).test.std() for net in c.index}
    left.errorbar(x, c.baseline, [stds[n] for n in c.index], fmt="o--", capsize=4, color="tab:blue",
                  label="baseline (alpha=0), mean ± std")
    for which, color, shift in (("validation", "tab:green", 1.02), ("test", "tab:red", 1.04)):
        left.plot(x * shift, c[f"{which}: test"], "s-", color=color, label=f"alpha chosen on {which}")
        right.errorbar(x * shift, c[f"{which}: gain"], c[f"{which}: se"], fmt="s-", capsize=4, color=color,
                       label=f"alpha chosen on {which}: gain ± SE")
        for xi, yi, a in zip(x * shift, c[f"{which}: test"], c[f"{which}: alpha"]):
            left.annotate(f"{a:g}", (xi, yi), textcoords="offset points", xytext=(4, -10 if which == "test" else 5),
                          fontsize=7, color=color)
    left.plot([t["params"]], [t["test"]], "*", ms=16, color="black", label="teacher 32x16")
    right.plot(x, c["teacher - baseline"], "o:", color="grey", lw=2, label="teacher − baseline (max. gain)")
    right.axhline(0, color="black", lw=1)
    ticks = list(x) + [t["params"]]
    labels = [f"{n}\n{p:,}" for n, p in zip(c.index, x)] + [f"32x16\n{t['params']:,}"]
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.minorticks_off()
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel("network, number of parameters (log scale)")
        ax.legend(fontsize=7)
    left.set_ylabel("test efficiency [%]")
    left.set_title("Test efficiency vs network size (numbers = chosen alpha)")
    right.set_ylabel("test gain vs baseline, same seed [pp]")
    right.set_title("Gain from distillation vs network size")
    fig.tight_layout()
    plt.show()


def best_net(df, networks=NETS, alphas=NET_ALPHAS, seeds=SEEDS3):
    """Which network gains most from distillation (largest paired test gain), for each way of choosing alpha.
    A gain counts as significant only if it is more than 2 standard errors above zero."""
    c = net_choices(df, networks, alphas, seeds)
    for which in ("validation", "test"):
        net = c[f"{which}: gain"].idxmax()
        r = c.loc[net]
        g, se = r[f"{which}: gain"], r[f"{which}: se"]
        sig = "significant (> 2 SE)" if g > 2 * se else "NOT significant (< 2 SE)"
        print(f"alpha chosen on {which:10s}: best network {net} ({int(r.params):,} par.), alpha={r[f'{which}: alpha']:g}, "
              f"gain {g:+.2f} ± {se:.2f} pp, {r[f'{which}: seeds > 0']} seeds > 0, "
              f"closes {r[f'{which}: gap closed']:.0f}% of the gap to the teacher -> {sig}")
    missing = [n for n in networks if n not in c.index]
    if missing:
        print(f"\nNot finished yet (not included): {', '.join(missing)}")
