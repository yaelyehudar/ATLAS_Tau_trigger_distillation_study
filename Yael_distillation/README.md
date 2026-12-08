# Knowledge distillation for the tau trigger: a simple start

**The question.** Can a much smaller trigger network do as well as the
current one, if it learns from the current network instead of only from the
true labels?

This folder has two short scripts:

- `1_nominal.py`: the current network (32 x 16), trained the usual way: **without** the idea.
- `2_distillation.py`: a network 5x smaller (8 x 4), trained **with** the idea.

## Contents

1. Quick start
2. What is in this folder
3. The physics in one page
4. The data: Signal and Background
5. What the network sees: the 46 inputs
6. How performance is measured
7. The nominal approach
8. The new idea: distillation and its loss function
9. Every code file, explained
10. What to expect
11. Next steps
12. Words you will meet

---

## 1. Quick start

Install once:

```bash
pip install torch numpy pandas matplotlib
```

Run from inside this folder:

```bash
python 1_nominal.py         # the current 32 x 16 network, a few minutes
python 2_distillation.py    # 32 x 16 teacher, then the 8 x 4 student, a few minutes
```

Each script prints the test efficiency for 3 seeds and saves it to
`results_nominal.csv` / `results_distillation.csv`.

On a Mac, if it is slow: `export OMP_NUM_THREADS=2` before running.

---

## 2. What is in this folder

```
Yael_distillation/
├── README.md               this file
├── 1_nominal.py            WITHOUT the idea: the 32 x 16 network, usual training
├── 2_distillation.py       WITH the idea: 32 x 16 teacher -> 8 x 4 student
├── helpers.py              loads the data and measures a trigger (used by both scripts)
├── common.py               the project's data and measurement tools (used by helpers.py)
├── src/                    four files from the main project
│   ├── training_data.py    reads Signal/ and Background/, aligns them, splits train/val/test
│   ├── features.py         turns the raw cells into network inputs ("features")
│   ├── model.py            the network classes (DynamicMLP is the one we use)
│   └── operating_point.py  finds the score cut for a given background rate
└── sample_data/            a small dataset (60,000 simulated collisions)
    ├── Signal/
    │   ├── signal_combined.npz    calorimeter cells of every TOB
    │   └── signal_combined.csv    one row per TOB: energy, position, truth label, ...
    └── Background/
        ├── bkg_combined.npz
        └── bkg_combined.csv
```

When you run the scripts, two more things appear: `results_*.csv` (your
results) and `__pycache__/` (Python's cache, ignore it).

---

## 3. The physics in one page

**Taus.** The tau is the heaviest lepton (1.78 GeV). It decays before
reaching the detector. In about two thirds of decays it gives one or three
charged pions ("1-prong" or "3-prong"), often with neutral pions (which turn
into photons) and an invisible neutrino. Taus matter for the Higgs boson
(H -> tau tau, HH -> bb tau tau) and for searches for new particles.

**Why taus are hard to find.** A tau looks like a narrow, compact jet in the
calorimeter. Ordinary quark and gluon jets and pile-up noise look similar and
are millions of times more common. Two things help: taus are **narrow**, and
their photons leave a **compact spot** in the electromagnetic calorimeter.

**The trigger.** The LHC collides protons 40 million times per second. Only
a tiny fraction can be stored. The first filter, **Level-1 (L1)**, decides in
about a microsecond, on FPGA electronics, using coarse calorimeter
information. Two consequences:

1. **The rate is fixed.** Each trigger gets a rate budget. A better trigger
   keeps more taus at the *same* background rate.
2. **The network must be tiny** to fit on an FPGA. That is why we use
   networks of about 2,000 weights, and why making them even smaller
   (this project) is useful.

**TOBs.** The L1 electronics find local energy deposits that might be a
tau: **TOBs** (Trigger OBjects). We keep up to 6 per collision, the 6 most
energetic. The network gives each TOB a score: how tau-like is it?

---

## 4. The data: Signal and Background

### Where it comes from

The data are **simulated** collisions, so for every TOB we know the truth:
was it made by a real tau or not?

- **Signal** (`sample_data/Signal/`): simulated collisions that **contain
  hadronic taus**. 20,000 events in the sample.
- **Background** (`sample_data/Background/`): simulated collisions **without**
  taus: ordinary jets and pile-up, the things the trigger must reject.
  40,000 events in the sample.

> *To fill in by the supervisor:* which simulated samples these are (physics
> process, generator, pile-up conditions) and how the TOBs and cells were
> produced from them.

**How a TOB gets its label (the truth matching).** A TOB is a real tau
(label 1) if a true tau from the simulation is within ΔR < 0.15 of it
(ΔR is the distance in η-φ). Otherwise it is label 0. The network never sees
this truth: it is only used to train it and to measure it.

Important details:

- A **Signal** event also has TOBs that are *not* taus (other deposits in the
  same collision). They have label 0. Only about 26% of TOBs in Signal events
  are taus.
- **Background** events have only label 0.
- Overall: 339,874 TOBs in 60,000 events, of which only **9% are real taus**.
  The classes are very unbalanced.
- Of the real taus, about 76% are 1-prong and 24% are 3-prong.

### What each file contains

The `.npz` files hold the calorimeter pictures, as arrays with one entry per
event and 6 TOB slots per event:

| Array | Shape (Signal) | What it is |
|---|---|---|
| `X_tensors` | (20000, 6, 5, 3, 3) | the **core**: 5 calorimeter layers, a 3 x 3 patch of cells around each TOB |
| `X_em2_tensors` | (20000, 6, 12, 12) | a wider, finer **12 x 12 picture of the EM2 layer** |
| `X_feats` | (20000, 6, 4) | 4 scalars: prongs, TOB pT, η and φ relative to the leading TOB |
| `y_tob` | (20000, 6) | truth label of each TOB |
| `y_event` | (20000,) | event-level label |
| `event_nums` | (20000,) | event number, to match with the CSV |

The `.csv` files have **one row per TOB**:

| Column | Meaning |
|---|---|
| `eventNumber` | which collision |
| `tob_index` | which of the (up to) 6 TOBs, 0 = most energetic |
| `signal` | **the label**: 1 = real tau (truth matched), 0 = not |
| `truth_pt` | true tau pT in **MeV** (only meaningful for real taus) |
| `prongs` | 1 or 3 for real taus, 0 otherwise |
| `tob_pt` | the energy L1 measures, in **MeV** (divide by 1000 for GeV) |
| `tob_eta`, `tob_phi` | position of the TOB |
| `tob_bdt` | score of the tau BDT used in the L1 trigger today (for comparison) |
| `Type` | `Signal` or `BKG`: which file the row came from |

`src/training_data.py` reads both files, lines up the CSV rows with the
`.npz` cells TOB by TOB, and builds one big table (`frame`) with one row per TOB.

### The split: train / validation / test

Events (not TOBs) are shuffled and split **70% / 10% / 20%**:

| Set | TOBs | Used for |
|---|---|---|
| train | 237,898 | the network learns on these |
| validation | 33,918 | to check training (used in the bigger study to pick the best epoch) |
| test | 68,058 | the final measurement, never seen in training |

The split is by **event**, because the trigger decision uses all TOBs of one
event together: they must stay in the same set.

---

## 5. What the network sees: the 46 inputs

Both scripts use the same 46 inputs per TOB (`FEATURES` in `helpers.py`):

| Input | Numbers | What it is |
|---|---|---|
| `core_tensors` | 45 | the 5 x 3 x 3 core: energy in 3 x 3 cells around the TOB, in each of 5 layers (4 electromagnetic + 1 hadronic) |
| `em2_best_3x3_fraction` | 1 | **"F"**: energy in the brightest 3 x 3 window of the 12 x 12 EM2 picture, divided by all EM2 energy. How compact the shower is: high for taus. |

Every input is **standardised** (mean 0, spread 1) using the training set only,
so the network sees numbers of similar size.

Other inputs exist in `src/features.py` (the full 12 x 12 EM2 picture,
`core_physics` with the TOB pT, shower widths, ...). You can try them later:
see next steps.

---

## 6. How performance is measured

Every result in this project uses the same trigger rule:

1. Every TOB gets a **score** from the network.
2. A TOB **passes** if its score is above a threshold (cut).
3. An event **fires** the trigger if **at least 2 TOBs** pass (a di-tau trigger).
4. The cut is chosen so that only **0.5% of background events** fire. This is
   the rate budget.
5. **Efficiency** = the fraction of real taus (in the test set) whose TOB passes.
   **Higher is better.**

Because the background rate is fixed, a higher efficiency really means a
better trigger. For reference, using the TOB pT itself as the score ("keep the
most energetic TOBs") gives **57.1%**.

The cut is found by `src/operating_point.py`; the whole measurement is
`evaluate()` in `common.py`, wrapped as `test_efficiency()` in `helpers.py`.

---

## 7. The nominal approach

This is what `1_nominal.py` does, and how the current trigger network is trained.

**The network** (`DynamicMLP` in `src/model.py`) is a multi-layer perceptron:

```
46 inputs -> 32 neurons -> 16 neurons -> 1 output
```

Each neuron computes a weighted sum of the previous layer and applies ReLU
(keep positive values, set negative ones to zero). The output is one number,
the **logit**; the sigmoid turns it into a score between 0 and 1.
Number of weights: (46 x 32 + 32) + (32 x 16 + 16) + (16 + 1) = **2,049**.

**The loss: binary cross-entropy (BCE).** For each TOB with label y (0 or 1)
and network score p (between 0 and 1):

```
BCE(p, y) = -[ y * ln(p) + (1 - y) * ln(1 - p) ]
```

- Real tau (y = 1): loss = -ln(p). Small if p is close to 1, large if p is close to 0.
- Not a tau (y = 0): loss = -ln(1 - p). Small if p is close to 0.

In the code this is `F.binary_cross_entropy_with_logits(logits, labels)`,
which takes the logit directly (numerically safer than applying the sigmoid
first).

**Training.** The training TOBs are shuffled and cut into **batches of 256**.
For each batch: compute the loss, compute how each weight should change
(`loss.backward()`), and take a step with the **Adam** optimiser (learning
rate 0.001). One pass over all training TOBs is an **epoch**; we do 10.

**Seeds.** The network starts from random weights. The **seed** fixes that
randomness, so a run can be repeated exactly. Different seeds give results
that differ by about ±0.5-1%: that is the noise level. Always look at
several seeds.

**The limit of nominal training.** The labels are only 0 or 1. A real tau
that looks exactly like background gets the same target (1) as an easy,
obvious tau. A small network is pushed just as hard on the hopeless cases as
on the easy ones.

---

## 8. The new idea: distillation and its loss function

This is what `2_distillation.py` does.

**The idea.** First train a bigger, better network: the **teacher** (here the
current 32 x 16 network). Then train a small network, the **student**
(8 x 4, 417 weights), to learn from two things:

- the **true label** (0 or 1), as before, and
- the **teacher's score**, a number between 0 and 1.

The teacher's score is richer than the label. It says *how* tau-like each TOB
is: 0.95 = "obviously a tau", 0.3 = "a tau, but it looks like background".
So the student learns which cases are easy and which are hard, and can spend
its few weights on the ones it can get right. The student keeps its small
size: only the training targets change.

**The new loss function.**

```
loss = (1 - alpha) * BCE(student, true label)  +  alpha * BCE(student, teacher score)
```

- The first part is the nominal loss.
- The second part is the same BCE, but the target is the teacher's score
  instead of 0 or 1 (BCE works with any target between 0 and 1).
- `alpha` (`ALPHA` in the script) sets the mix: 0 = nominal training,
  0.5 = half and half (our default), 1 = learn only from the teacher.

In the code, it is three lines added to the training loop (marked
`<-- THE NEW IDEA` in `2_distillation.py`):

```python
loss = F.binary_cross_entropy_with_logits(logits, y_train[rows])                     # true label
if teacher_scores is not None:
    loss_teacher = F.binary_cross_entropy_with_logits(logits, teacher_scores[rows])  # teacher's score
    loss = (1 - ALPHA) * loss + ALPHA * loss_teacher                                 # mix the two
```

The teacher's scores are computed **once**, after the teacher is trained, for
every training TOB: `teacher_scores = sigmoid(teacher logits)`.

**A worked example.** One real tau (label 1) that looks like background. The
student currently gives it 0.10; the teacher gives it 0.30.

| | Nominal | Distillation (alpha = 0.5) |
|---|---|---|
| Loss | -ln(0.10) = 2.30 | 0.5 x 2.30 + 0.5 x 0.76 = 1.53 |
| Push on the student's output* | 0.10 - 1 = **-0.90** (hard push to 1) | 0.5 x (0.10 - 1) + 0.5 x (0.10 - 0.30) = **-0.55** (gentler) |

\* the gradient of the loss with respect to the logit: for BCE it is simply
(score - target).

For an easy tau the teacher says about 0.95, so the student is still pushed
hard towards 1. The teacher tells the student where to push hard and where
not to.

**One rule: the teacher must be clearly better than the student.** The
student can only learn what the teacher knows. That is why the student here is
smaller (8 x 4) than the teacher (32 x 16). An earlier test with big CNN
teachers that were barely better than the 32 x 16 network gave no gain.

**Optional: temperature.** In the literature (Hinton et al. 2015) the
teacher's scores are often softened with a temperature T: use
sigmoid(teacher logit / T) as target, divide the student's logit by T too in
that term, and multiply the term by T x T. T = 1 is what we use here.

---

## 9. Every code file, explained

### `1_nominal.py` (without the idea)

1. Loads the data and the 46 inputs (`load_everything()` from `helpers.py`).
2. `train(hidden, seed)`: builds a network with the given hidden layers,
   trains it for `EPOCHS` epochs with the BCE loss on the true labels.
3. Trains `NETWORK = [32, 16]` for each seed in `SEEDS` and prints the test
   efficiency.
4. Saves `results_nominal.csv`.

Settings at the top: `NETWORK`, `EPOCHS = 10`, `BATCH = 256`, `SEEDS = [1, 2, 3]`.

### `2_distillation.py` (with the idea)

1. Loads the data, as above.
2. `train(hidden, seed, teacher_scores=None)`: the same loop as in
   `1_nominal.py`, plus the three distillation lines when `teacher_scores` is given.
3. **Step A**: trains the teacher (`TEACHER = [32, 16]`) the normal way and
   prints its efficiency.
4. Computes the teacher's score (0 to 1) for every training TOB.
5. **Step B**: trains the student (`SMALL = [8, 4]`) with the teacher, for each
   seed, and prints the efficiency.
6. Saves `results_distillation.csv` (including the teacher's efficiency).

Settings: `SMALL`, `TEACHER`, `ALPHA = 0.5`, `EPOCHS`, `BATCH`, `SEEDS`.

### `helpers.py`

The pieces both scripts share, so that the scripts only contain training:

| Function | What it does |
|---|---|
| `load_everything()` | loads `sample_data/`, splits it, builds and standardises the 46 inputs. Returns `frame, labels, split, X`. |
| `network_logits(model, X, idx)` | the network's output (logit) for the TOBs `idx` |
| `test_efficiency(model, X, frame, split)` | tau efficiency on the test set at 0.5% background rate |

### `common.py`

The project's tools for data and measurement (no PyTorch), shared with the
other student scripts so every result is measured the same way.

| Function | What it does |
|---|---|
| `load_data(folder, seed)` | reads Signal/ and Background/ (via `src/training_data.py`), returns the table `frame`, the `labels` and the 70/10/20 `split` |
| `get_inputs(data, features)` | builds the input matrix for a list of feature names |
| `standardise(X, train_idx)` | mean 0, spread 1, using the training set only |
| `evaluate(frame, scores, idx)` | the trigger measurement of section 6: threshold, background rate, efficiency |
| `efficiency_vs_pt(passed, truth_pt_gev)` | efficiency in bins of true tau pT (the "turn-on curve"), with error bars |
| `region_efficiencies(...)` | efficiency in the pT regions 25-32, 32-40, 40-60, 60-120 GeV |
| `tob_pt_scores(frame)` | the simplest trigger: TOB pT as the score (57.1%) |
| `feature_layout(...)`, `save_json(...)`, `TEACHER_FEATURES`, `STUDENT_FEATURES` | used by the bigger study in `Yael_later/code`, not needed here |

### `src/` (from the main project, do not edit)

| File | What it does |
|---|---|
| `training_data.py` | reads the `.npz` and `.csv` files, matches them TOB by TOB, builds the `frame` table (label = the `signal` column), and makes the event-level split. Keeps a cache so data are read once per run. |
| `features.py` | `FEATURE_REGISTRY`: every input the network can use, by name (`core_tensors`, `em2_best_3x3_fraction`, `em2_all_cells`, `core_physics`, shower widths, ...). Look here to find out what an input is. |
| `model.py` | `DynamicMLP` (the network used here; `forward_logits()` gives the logit) and `TensorCNN` (convolutional networks, used in the bigger study) |
| `operating_point.py` | finds the lowest score cut at which at most the target fraction of background events has 2 passing TOBs |

### `sample_data/`

See section 4. For the **full dataset** (about 10x larger), point the scripts
to it: in `helpers.py`, replace `HERE / "sample_data"` with the path to the
folder that contains `Signal/` and `Background/`.

---

## 10. What to expect

First run on the sample (3 seeds, 10 epochs):

| Script | Network | Test efficiency |
|---|---|---|
| `1_nominal.py` | 32 x 16, the current network | 68.7% (68.2 - 69.0%) |
| `2_distillation.py` | 8 x 4 with the 32 x 16 teacher | 68.5% (67.8 - 69.1%) |
| (teacher in step A) | 32 x 16 | 69.1% |
| (reference) | TOB pT as the score | 57.1% |

So the 8 x 4 network with a teacher **does as well as the current network with
5x fewer weights** (417 instead of 2,049). In a longer study (7 seeds, best
epoch on validation), the 8 x 4 network *without* a teacher reached 67.7%, so
the teacher adds about +0.7%, mostly for taus between 20 and 50 GeV.

Differences of about 1% between seeds are normal: always look at the mean
over seeds.

---

## 11. Next steps

1. **Run both scripts** and write down the numbers. Does the 8 x 4 network
   with the teacher come close to the 32 x 16 network?
2. **Did the teacher help?** In `1_nominal.py` set `NETWORK = [8, 4]` and run
   it again: the small network *without* a teacher. Compare it seed by seed
   with `2_distillation.py` (same seed = same starting weights).
3. **More seeds.** Set `SEEDS = [1, 2, 3, 4, 5, 6, 7]`. Compute the mean gain
   and its standard error (std / sqrt(number of seeds)). Is the gain more than
   about 2 standard errors?
4. **Where in pT does it help?** Use `efficiency_vs_pt()` from `common.py` to
   plot efficiency against true tau pT for nominal and distilled. The trigger
   cares most about 25-40 GeV.
5. **How much to listen to the teacher.** Try `ALPHA = 0.25, 0.5, 0.75, 1.0`.
6. **Student size.** Try `SMALL = [4, 2]`, `[8, 4]`, `[16, 8]`. How small can
   the network get and still match the current one?
7. **A softer teacher (temperature).** Try T = 2 (section 8).
8. **A stronger teacher.** Make the teacher bigger (`TEACHER = [64, 32]`) or
   train it longer. Remember: the teacher must be clearly better than the student.
9. **Other inputs.** Add `"core_physics"` (TOB pT, prongs, position) to
   `FEATURES` in `helpers.py`. Does the student need the same inputs as the teacher?
10. **Full dataset.** When the sample shows a consistent gain, repeat on the
    full data (about 10x more taus), where small differences can really be measured.

---

## 12. Words you will meet

| Word | Meaning |
|---|---|
| TOB | Trigger OBject: a candidate energy deposit found by L1. Up to 6 per collision. |
| L1 | Level-1 trigger: the first, very fast filter, on FPGA electronics |
| pT | transverse momentum: the energy perpendicular to the beam |
| η, φ | position in the detector (η along the beam direction, φ around it) |
| ΔR | distance in η-φ: sqrt(Δη² + Δφ²) |
| 1-prong / 3-prong | tau decays with 1 or 3 charged pions |
| EM2 | the second layer of the electromagnetic calorimeter, where photons deposit most energy |
| Pile-up | extra proton collisions in the same bunch crossing |
| Label | the truth: 1 = real tau, 0 = not (known from simulation) |
| Logit | the network's raw output; sigmoid(logit) = score between 0 and 1 |
| BCE | binary cross-entropy, the loss for yes/no problems |
| Epoch | one pass over all training TOBs |
| Seed | fixes the random starting weights and the shuffling, so runs can be repeated |
| Teacher / student | the bigger network that teaches / the smaller one that learns |
| alpha | how much the student listens to the teacher |
| Background rate | fraction of background events that fire the trigger; fixed at 0.5% |
| Efficiency | fraction of real taus that pass; higher is better |
