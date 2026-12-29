# Yael's distillation study: what was done and how to continue

This folder holds Yael's runs and analysis of **knowledge distillation for the ATLAS L1 tau trigger**. A small student MLP learns from a larger teacher MLP. The question is whether the student gets closer to the teacher's efficiency at the same background rate.

Background on the physics, the data and the code is in the two READMEs Yael received with the code (written by Magda):

- [`../README.md`](../README.md): the physics, the 46 inputs, and how performance is measured.
- [`../code/README.md`](../code/README.md): the training scripts, the distillation loss and the teacher choices.

The step-by-step instructions followed here are in [`../What_to_run_tau_distillation.pdf`](../What_to_run_tau_distillation.pdf).

**To see the results quickly, open [`Distillation_summary.ipynb`](Distillation_summary.ipynb).** It runs in a few seconds and only reads saved results.

---

## 1. Where things are

```
Yael_distillation/
├── What_to_run_tau_distillation.pdf   instructions (Runs 1-9 follow it, with the changes listed below)
├── Yael_tests/                        <- Yael's notebooks
│   ├── README.md                      this file
│   ├── Distillation_summary.ipynb     SHORT summary: tables + plots of every study (start here)
│   ├── Distillation_results.ipynb     FULL log: every run, its command, explanation and results
│   ├── Distillation_net_size_sweep.ipynb  Run 10: students of 5 sizes (201 to 1,441 parameters)
│   └── Distillation_Updates_TODO.ipynb  to-do list and notes from meetings
└── code/
    ├── train_teacher.py, train_student.py, training.py, models.py, common.py   training (Magda's)
    ├── compare.py                     compare runs in one folder (Magda's, 2 options added)
    ├── compare_seeds.py               NEW: per-seed comparison, paired gain (Runs 6, 9)
    ├── compare_alpha.py               NEW: alpha scan, chooses alpha on validation (Run 7)
    ├── compare_temp.py                NEW: temperature scan, chooses T on validation (Run 8)
    ├── summary_tools.py               NEW: tables and plots used by the summary and net-size notebooks
    ├── run_net_size_sweep.py          NEW: trains the net-size sweep (Run 10)
    ├── runs/                          sample-data results (Runs 1-3). Do not rename or move.
    └── run_full_data/                 full-data results (Runs 5-9)
        ├── teacher_mlp/               teacher 32x16 (Run 5)
        ├── seed_sweep/                8x4, alpha 0 and 0.5, 7 seeds (Run 6)
        ├── alpha_sweep/               8x4, alpha 0.25 / 0.75 / 1, 3 seeds (Run 7)
        ├── temp_sweep/                8x4, alpha 0.75, T 2 / 4, 3 seeds (Run 8)
        ├── small_net/                 4x2 students, 3 seeds (Run 9, plus alpha = 1 for Run 10)
        └── net_size_sweep/            12x6, 16x8, 24x12 students, 3 seeds (Run 10)
```

Each run folder holds `metrics.json` (settings, validation history, test efficiency per pT region), `curves.npz` (pass/fail of every test tau, for the efficiency-vs-pT plots) and `model_weights.pt`. The comparison scripts write their CSV files and PNG plots into the same folder as the runs.

**Data.** The full data is **not in git** (too large). `full_data.zip` is in Google Drive. On Yael's Mac it is unzipped at `/Users/user/Desktop/TauTrigger/full_data` (`Signal/signal_combined.npz` and `Background/bkg_combined.npz`). The full data has about 321k events: 72k signal and 249k background, with up to 6 candidate objects each. All full-data commands pass it with `--data-dir`. The small sample is in `code/sample_data/` and is selected with `--sample`.

---

## 2. Setup used in all runs

| | |
|---|---|
| Student | MLP on 46 inputs (45 core cells + EM2 fraction). 8x4 = **417 parameters**; 4x2 = 201. |
| Teacher | MLP 32x16, **2,049 parameters**, same inputs (`--teacher mlp`) |
| Loss | `(1-α)·BCE(student, label) + α·T²·BCE(student/T, teacher/T)`. α = 0 is the **student α=0** (trained alone, no teacher). |
| Baseline | The **TOB pT cut**: no network, only a cut on the TOB pT (58.04% on the full data, 57.06% on the sample). Every result is also given relative to it and to the teacher. |
| Split | 70 / 10 / 20 by event, `--split-seed 42`. Teacher and students use the same split. |
| Seeds | `--init-seed` sets the student's starting weights. The same seeds are used for every setting. |
| Metric | **Efficiency** = fraction of true taus kept when the cut lets through **0.5% of background events** (an event fires if ≥ 2 objects pass). Also given per truth-pT region: 25–32, 32–40, 40–60, 60–120 GeV. |
| Epochs | 20. The weights of the epoch with the best **validation** efficiency are kept. |

---

## 3. The workflow, run by run

All commands are run from `code/`. Each section of `Distillation_results.ipynb` has a code cell that runs these commands. It skips runs that already have a `metrics.json`, so re-running a cell does not retrain anything.

| Run | What | Training | Output | Compared with |
|---|---|---|---|---|
| 1 | 8x4 student α=0, sample data | `train_student.py --hidden 8 4 --alpha 0 --init-seed 42 --sample` | `runs/` | – |
| 2 | Teacher, sample data | `train_teacher.py --model mlp --sample --epochs 20` | `runs/teacher_mlp` | – |
| 3 | 8x4 distilled, α=0.5, sample data | `train_student.py --hidden 8 4 --alpha 0.5 --teacher mlp --init-seed 42 --sample` | `runs/` | `compare.py` |
| 4 | Seeds 1–3 on the sample (10 epochs) | `distillation_example.py` | printed only, not saved | – |
| 5 | Teacher, **full data** | `train_teacher.py --model mlp --data-dir <full_data> --out run_full_data/teacher_mlp --epochs 20` | `run_full_data/teacher_mlp` | – |
| 6 | 8x4, α = 0 and 0.5, **7 seeds** (1, 2, 3, 4, 42, 123, 456) | `train_student.py --hidden 8 4 --alpha A --init-seed S --data-dir <full_data> --out-dir run_full_data/seed_sweep [--teacher mlp --teacher-dir run_full_data/teacher_mlp]` | `seed_sweep/` | `compare_seeds.py` |
| 7 | α = 0.25, 0.75, 1, seeds 1, 42, 123 | same, `--out-dir run_full_data/alpha_sweep` | `alpha_sweep/` | `compare_alpha.py` |
| 8 | T = 2, 4 at the α chosen in Run 7 (0.75) | same plus `--temperature T`, `--out-dir run_full_data/temp_sweep` | `temp_sweep/` | `compare_temp.py` |
| 9 | 4x2 student: α = 0, 0.5, 0.75 (T = 1) and 0.75 (T = 2) | `--hidden 4 2 ... --out-dir run_full_data/small_net` | `small_net/` | `compare_seeds.py` + notebook plot |
| 10 | Net-size sweep: 4x2, 8x4, 12x6, 16x8, 24x12 (201 to 1,441 parameters), α = 0, 0.5, 0.75, 1, seeds 1, 42, 123 | `run_net_size_sweep.py` (36 runs, skips finished ones), plus `--hidden 4 2 --alphas 1 --out-dir run_full_data/small_net` (3 runs; the other 4x2 and 8x4 runs are reused) | `net_size_sweep/`, `small_net/` | `Distillation_net_size_sweep.ipynb` |

Run names are created automatically (a run folder called `..._baseline_...` is a student α=0): `student_mlp8x4_baseline_s42`, `student_mlp8x4_from_mlp_a0.75_T2_s1`, and so on.

**Differences from the PDF instructions:**
- The full data is given with `--data-dir`, not `TAU_DATA`.
- The sample results stay in `runs/`; the PDF says to rename them to `runs_sample`.
- Full-data results go to `run_full_data/<study>/` instead of `runs/`.
- In Runs 8 and 9, α (and T) are the values **chosen on validation** in the previous runs, not 0.5.

### Code changes made for this

- `train_student.py`: new `--out-dir` (the folder for the run; default `runs`).
- `compare.py`: new `--runs-dir` (the folder to compare) and `--teacher-dir` (a teacher in another folder). With no options it behaves exactly as before.
- `compare_seeds.py`, `compare_alpha.py`, `compare_temp.py`, `summary_tools.py`: new analysis scripts (see section 5). They only read saved results.

---

## 4. Rules used in the analysis

These matter, because the effects are small (a few tenths of a percent):

1. **Choose on validation, report test.** α and T are chosen by the mean *validation* efficiency over the seeds. Choosing on test makes the result look better than it is. The summary notebook also shows the choice on test, marked as "for reference".
2. **Paired gain.** The gain is the distilled student minus the student α=0 **with the same seed**, which removes part of the seed noise. It is reported as mean ± standard error (std / √n_seeds), with the number of seeds where it is positive.
3. **Same seeds for every setting.** Never pick seeds after seeing the results.
4. **pp** = percentage points (68.5% → 68.7% is +0.2 pp).
5. **Seed noise is large.** The 8x4 student α=0 varies by ±0.4 pp between seeds and the 4x2 by up to ±1 pp. With 3 seeds, a gain below about 0.2–0.3 pp cannot be resolved.

---

## 5. Analysis tools

| Tool | Use |
|---|---|
| `compare.py --runs-dir F --teacher-dir run_full_data/teacher_mlp` | One table and one efficiency-vs-pT plot for a folder. Shows only the **first seed** of each setting. |
| `compare_seeds.py --runs-dir F --teacher-dir ...` | Every seed, spread over the seeds, paired gain per pT region. Writes `seeds_*.csv` and `seeds_*.png`. |
| `compare_alpha.py --runs-dir F1 F2 ... --seeds 1 42 123 --out-dir F` | Combines folders, chooses α on validation, gain per α and per region. Writes `alpha_*.csv` and `alpha_*.png`. |
| `compare_temp.py --alpha 0.75 --runs-dir F1 F2 F3 --seeds 1 42 123 --out-dir F` | The same for T: gain vs the student α=0 and vs T = 1. Writes `temp_*.csv` and `temp_*.png`. |
| `summary_tools.py` (imported by the summary notebook) | `compare_table`, `region_table`, `choose`, `best_settings`, `summary_table`, `plot_pt`, `plot_seeds`, `plot_scan`, `plot_params`. Every table starts with the baseline (TOB pT cut) and the teacher, and gives each model's difference to both, with validation and test shown separately. |

**To add a new study**, train the runs into a new folder `run_full_data/<name>/` with `--out-dir`. Then add a part to `Distillation_summary.ipynb` that calls `st.compare_table(df, [S(0), S(alpha, T, network)])` and similar. `load_students()` finds every run under `run_full_data/` automatically.

---

## 6. Results so far

Test efficiency (%), with the paired gain vs the student α=0 in brackets. The teacher was trained once. The baseline (TOB pT cut) is 58.04% on the full data (57.06% on the sample), so every network is about 9–12 pp above it.

| Study | Seeds | Student α=0 | Chosen on validation | Chosen on test (reference) | Teacher |
|---|---:|---:|---|---|---:|
| Runs 1–3, sample data | 1 | 67.74 | α=0.5: 69.27 (+1.53) | same | 69.73 |
| Run 6, full data | 7 | 68.49 | α=0.5: 68.55 (+0.06 ± 0.09) | same | 69.78 |
| Run 7, α scan | 3 | 68.42 | α=0.75: 68.44 (+0.02) | α=0.5: 68.66 (+0.24) | 69.78 |
| Run 8, α and T | 3 | 68.42 | α=0.75, T=2: 68.53 (+0.11) | α=0.5, T=1: 68.66 (+0.24) | 69.78 |
| Run 9, 4x2 student | 3 | 67.48 | α=0.75, T=2: 67.36 (−0.12) | α=0.5, T=1: 67.61 (+0.13) | 69.78 |
| Run 10, 4x2 (201 par.) | 3 | 67.48 | α=0.75: 67.57 (+0.09) | α=0.5: 67.61 (+0.13) | 69.78 |
| Run 10, 12x6 (649 par.) | 3 | 68.68 | α=0.75: 69.04 (+0.36) | α=1: 69.15 (+0.47) | 69.78 |
| Run 10, **16x8** (897 par.) | 3 | 69.09 | **α=0.75: 69.60 (+0.51 ± 0.18)** | same | 69.78 |
| Run 10, 24x12 (1,441 par.) | 3 | 69.38 | α=0.75: 69.72 (+0.34 ± 0.16) | same | 69.78 |

**Run 10: test efficiency vs network** (from 417 parameters up; mean ± std over 3 seeds). The distilled students (green: α chosen on validation, red: α chosen on test) are above the student α=0 (blue) for every size, and the distilled 24x12 almost reaches the teacher. The baseline (TOB pT cut) is the dashed line below the axis break. Made by `st.plot_net_efficiency` in `Distillation_net_size_sweep.ipynb`, which rewrites the file when run.

![Test efficiency vs network](figures/net_size_efficiency.png)

The next three plots show the same test results as a gain over three different references (mean ± standard error over 3 seeds). They are made by `st.plot_net_gain` in the same notebook, which also rewrites these files when run.

**Run 10: test gain vs baseline (TOB pT cut).** Every network is more than 10 pp above the baseline, and most of that is there without the teacher (blue, student α=0). The distance from blue to green or red is the part that comes from distillation. The grey line is teacher − baseline (+11.74 pp).

![Test gain vs baseline](figures/net_size_gain_vs_baseline.png)

**Run 10: test gain vs teacher.** The grey line at 0 = as good as the teacher. With α chosen on validation, the difference shrinks from −1.34 pp (8x4) to −0.06 pp (24x12); the student α=0 is still 0.40 pp below the teacher at 24x12. The teacher was trained once, so its own uncertainty is not in the error bars.

![Test gain vs teacher](figures/net_size_gain_vs_teacher.png)

**Run 10: test gain vs student α=0** (same network and seed). This is the gain from distillation alone. With α chosen on validation it is about zero for 8x4 and largest for 16x8 (+0.51 ± 0.18 pp). The grey line is teacher − student α=0, the gain needed to reach the teacher.

![Test gain vs student α=0](figures/net_size_gain_vs_student.png)

**Main conclusions:**
- The teacher is about **1.3 pp** better than the 8x4 student α=0 on the full data. Distillation recovers at most about 0.1–0.2 pp of that, which is within the seed noise, for every α and T tried on the 8x4 and 4x2 students (Runs 6–9). Larger students do better (Run 10).
- The large +1.53 pp on the sample data was one seed. With 7 seeds on the full data it is +0.06 pp. On validation the sample-data gain was even negative.
- The smaller 4x2 network does **not** gain more from the teacher. Halving the network costs about 0.9 pp, much more than any distillation gain.
- The one consistent effect: every distilled setting gains about +0.3 to +0.8 pp at **40–60 GeV**, balanced by small losses at other pT values, because the background rate is fixed.
- **Run 10: larger students gain more.** The small students (4x2, 8x4) gain about 0.1 pp or less. From 649 parameters up the gain is +0.3 to +0.5 pp, positive in every seed from 16x8 up. 16x8 gains most (+0.51 ± 0.18 pp, 74% of its gap to the teacher). The distilled 24x12 reaches 69.72%, almost the teacher's 69.78%. α = 0.75 is chosen on validation for every size. Networks of the same size trained alone like the teacher (batch 1,024) are no better than the student α=0 (16x8: 69.05%, 24x12: 69.03%), so the distilled students beat them by +0.55 and +0.69 pp. This is still only 3 seeds: confirm 16x8 with more seeds.

---

## 7. Practical notes

- **Run time:** one 8x4 or 4x2 student on the full data takes about 3–4 minutes on the Mac. If the Mac sleeps (lid closed, on battery), training pauses, and a run can take an hour. Keep the lid open and the charger in, or run `caffeinate -i` in a terminal.
- **Interrupted runs:** a run without `metrics.json` did not finish. Re-run the notebook cell; finished runs are skipped (`SKIP_DONE = True`). Delete any empty run folder first.
- **Notebooks in VS Code:** if a notebook has unsaved changes, VS Code shows its own copy and won't show edits made to the file on disk. Save first, or use *Revert File*.
- **Teacher curves:** `run_full_data/teacher_mlp/tob_baseline.json` also holds the TOB pT-cut baseline (58.04% on the full data), which is used in every comparison.
- **Two teachers:** the sample teacher (`runs/teacher_mlp`, validation 69.37%, test 69.73%) and the full-data teacher (`run_full_data/teacher_mlp`, validation 70.37%, test 69.78%) are different networks. Compare full-data students only with the full-data teacher.

---

### Run 10: net-size sweep

The question is whether a student between the 8x4 and the teacher size gains more from distillation. For **each network, α is chosen from that network's own runs**, once on validation and once on test (for reference). Unlike Runs 8–9, the 8x4 choice is not reused, because the best α can depend on size. Every network is compared with the baseline (TOB pT cut), its own student α=0 and the teacher. The gain is also given as **gap closed** = gain ÷ (teacher − student α=0), so networks whose student α=0 is already close to the teacher are not penalised. 16x8 and 24x12 are also trained **alone like the teacher** (α = 0, batch size 1,024 as in `train_teacher.py`, run names `student_mlp16x8_teacher_recipe_s*`), to compare the distilled students with regular networks of the same size: `run_net_size_sweep.py --teacher-recipe --hidden 16 8`. The best network is the one with the largest gain, and it counts only if that gain is more than 2 SE above zero. Notebook: [`Distillation_net_size_sweep.ipynb`](Distillation_net_size_sweep.ipynb).

## 8. Open questions and next steps

- **Teacher seeds:** the teacher was trained once. `train_teacher.py` ties its starting weights to `--split-seed`, so an `--init-seed` option is needed first. More teacher seeds would give the teacher an error bar and show whether the results depend on this one teacher.
- **Confirm Run 10:** train 16x8 (and 24x12) with α = 0 and 0.75 on the 7 seeds of Run 6.
- **40–60 GeV effect:** confirm it with more seeds (for example the 7 seeds of Run 6) at the chosen α, deciding beforehand that this is the region being tested.
- **T scan at α = 0.5:** not trained (6 runs), in case α = 0.5 is preferred.
- **Other networks and teachers:** a stronger or richer-input teacher (`cnn_rich` and others in `models.py`), or Tomer's network.
