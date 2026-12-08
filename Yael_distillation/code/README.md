# Knowledge distillation for the L1 tau trigger network

A BSc project: can a small trigger network learn better if it copies a big
"teacher" network instead of learning only from the true labels?

For the physics and machine-learning background, read the project document first (ask your supervisor for the link).

**Where the code and data are.** This folder contains everything needed for the small sample: the scripts, a copy of the four project files they use (`src/`), and `sample_data/`. Add `--sample` to any script to use it.
For the **full** dataset, the scripts look for a folder with `Signal/` and `Background/`: set it with `export TAU_DATA=/path/to/Tau-Trigger-NN` (on your supervisor's Mac it is found automatically in `~/Desktop/Max/Tau-Trigger-NN`).

## 1. The idea in five sentences

Our trigger network is a small MLP (32 x 16, about 2,000 parameters), because the trigger needs a small, fast network.
It is normally trained with labels 1 (tau) or 0 (not a tau).
In **knowledge distillation** we first train a much bigger **teacher** network, and then train the small **student** to reproduce the teacher's scores.
The teacher's scores are "soft" (for example 0.3 for a tau that looks like background), which is an easier and more informative target than a hard 0 or 1.
The student keeps its small size; only the way it is trained changes.

```
  data  ───►  TEACHER (big, trained first)  ──scores──►  STUDENT (32x16)
                                                  ▲
                                     true 0/1 labels ┘  (mixed with weight 1 - alpha)
```

Background reading: [Hinton, Vinyals, Dean, *Distilling the Knowledge in a Neural Network* (2015)](https://ar5iv.arxiv.org/html/1503.02531).

## 2. The two tests (Yuval's suggestions)

| Test | Teacher | Question |
|---|---|---|
| **A** | A much larger network on the **same inputs** as the student (CT+F). Default: `cnn_same`. | Does a bigger network's knowledge help the small one, with no new information? |
| **B** | A large network on **richer inputs**: also the full 12x12 EM2 image (and, later, supercells / more cells and layers if available). Default: `cnn_rich`. | Does a teacher that sees more detail help more? |

In both tests the student is the same small MLP on CT+F (45 core cells + EM2 fraction), and it is compared with the **same MLP trained normally** (no teacher).

## 3. The loss

```
loss = (1 - alpha) * BCE(student, true label)  +  alpha * BCE(student, teacher score) * T^2
```

| Setting | Meaning |
|---|---|
| `alpha = 0` | Ordinary training. **This is the baseline** you compare against. |
| `alpha = 0.5` | Half true labels, half teacher. |
| `alpha = 1` | Learn only from the teacher. |
| `T` (temperature) | `T > 1` makes the teacher scores softer (closer to 0.5). `T = 1` leaves them unchanged. |

The code is in `distillation_loss()` in `training.py`. It is about 10 lines and is the only new idea in this project.

## 4. How performance is measured

Exactly as in the main study:

- The score cut is chosen so that only **0.5% of background events** fire the trigger. An event fires when at least **2 objects** pass the cut.
- **Efficiency** = fraction of truth-matched taus that pass the cut, on the **test** set.
- The best epoch is chosen on the **validation** set. The test set is only used at the end.
- Teachers and students use the **same 70/10/20 split** (`--split-seed 42`).

## 5. Files

| File | What it does |
|---|---|
| `common.py` | Loads the data and computes efficiencies. Reuses `../src`. No PyTorch. |
| `models.py` | The ready-made networks (see the table below). |
| `training.py` | The distillation loss and the training loop. |
| `train_teacher.py` | Step 1: trains one teacher (`--model`) and saves its score for every object in `runs/teacher_<model>/`. |
| `train_student.py` | Step 2: trains one student (`--teacher`, `--alpha`, `--temperature`, `--init-seed`). |
| `compare.py` | Step 3: table and plot of all runs. |
| `run_all.sh` | Runs both tests: the two teachers, then the student with no teacher / teacher A / teacher B, 3 seeds each. |
| `sample_data/` | A small sample (20k signal + 40k background events) for quick tests. |

Networks (defined in `models.py`, built with the project's own `DynamicMLP` and `TensorCNN`):

| Name | Role | Inputs | Network | Parameters |
|---|---|---|---|---|
| `cnn_same` | teacher, test A (default) | CT+F (46) | three CNN branches on the 5x3x3 core (1x1, 2x2, two 3x3 layers; 64 filters each), head 256 x 128 x 64 | 313,217 |
| `mlp_same` | teacher, test A | CT+F (46) | MLP 256 x 128 x 64 | 53,249 |
| `cnn_rich` | teacher, test B (default) | 195: core, scalars, full 12x12 EM2, fraction, width | two core branches + 3-layer CNN on EM2, head 128 x 64 | about 143k |
| `mlp_rich` | teacher, test B | 195 | MLP 256 x 128 x 64 | 91,393 |
| `mlp` | student (default) | CT+F (46) | MLP 32 x 16 | 2,049 |
| `cnn_e1v4` | student (optional) | core, 12x12 EM2, fraction | the E1+V4 CNN from the talk | 9,221 |

## 6. How to run

Install once: `pip install torch numpy pandas matplotlib` (or use the project's `requirements.txt`).

Always run from inside the `distillation/` folder.

**Quick test on the sample (a laptop is fine):**
```bash
bash run_all.sh --sample
```

**The real study (full data, use a GPU node):**
```bash
bash run_all.sh
```

**Or step by step:**
```bash
python train_teacher.py --model cnn_same                   # teacher for test A
python train_teacher.py --model cnn_rich                   # teacher for test B
python train_student.py --alpha 0                          # student, no teacher (baseline)
python train_student.py --alpha 0.5 --teacher cnn_same     # student, test A
python train_student.py --alpha 0.5 --teacher cnn_rich     # student, test B
python compare.py                                          # table + plot
```

Results appear in `runs/`: `comparison.csv`, `summary.csv` (mean over seeds) and `efficiency_vs_pt.png`.

## 7. A first look (sample only, not a result)

A quick test on the small sample with the two **MLP** teachers, using a NumPy copy of the same network and loss
(1/5 of the data, so about 6,000 test taus and roughly ±0.6% statistical uncertainty).
Test set, 0.5% background-event FPR, students averaged over 3 seeds:

| Model | Test efficiency |
|---|---|
| TOB pT baseline | 57.1% |
| Teacher A `mlp_same` (53k parameters, same inputs) | 69.0% |
| Teacher B `mlp_rich` (91k parameters, richer inputs) | 68.4% |
| Student, no teacher (baseline) | 68.7% ± 1.1% |
| Student from teacher A, alpha = 0.5 | 67.8% ± 0.7% |
| Student from teacher B, alpha = 0.5 | 68.6% ± 1.0% |

**What this shows:** on the sample, neither MLP teacher is clearly better than the small student, so neither can help it.
The first real task is therefore to get a teacher that is **clearly better** than about 68.7%:
train on the full data (on the sample the teachers over-fit after a few epochs) and use the CNN teachers (`cnn_same`, `cnn_rich`), which are the defaults.
For reference, the E1+V4 CNN from the talk reached 69.6% on the full data.

## 8. Things to watch

- **The teacher must be clearly better than the student.** Distillation can only pass on what the teacher knows. Always check the teacher's efficiency first.
- **Use several seeds.** Differences of about 1% are similar to the seed-to-seed spread. Compare means over at least 3 seeds.
- **Same split everywhere.** `train_student.py` stops with an error if the teacher was trained on different data or a different split.
- **Teacher scores on its own training data** are a bit over-confident (the teacher has seen those events). This is standard practice, but see exercise 5.

## 9. Exercises (roughly in order)

1. Run `bash run_all.sh --sample`, open `runs/efficiency_vs_pt.png` and explain every curve.
2. Run on the full data. Are the teachers clearly better than the baseline student? Does either test beat the baseline, averaged over 3 seeds?
3. Scan alpha (0, 0.25, 0.5, 0.75, 1) and temperature (1, 2, 4) for the better test. Where in pT does any gain appear?
4. Make the teachers stronger: more filters, more layers, more epochs (edit `models.py`). Does a better teacher give a better student?
5. Cross-fitted teacher: split the training set in two halves, train one teacher on each, and give each half the scores from the teacher that did **not** see it. Does this help?
6. Test B with even richer data: if supercells or more cells/layers are available in the samples, add them as teacher inputs (new features in `../src/features.py`).
7. Try other students: `--model cnn_e1v4`, or MLP inputs `--features core_tensors` (CT only). For which student does distillation help most, and why?
8. Combine with the main project's tricks: inverse-frequency weighting and constrained fine-tuning (`../src/losses.py`, `../src/constrained_training.py`).
