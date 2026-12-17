# LE-Myo

**Label-Efficient Personalization of Multimodal Hand Gesture Recognition for Myoelectric Interfaces**
PyTorch code of the LE-Myo framework: hand gesture recognition from surface electromyography (sEMG)
and accelerometry (ACC), personalized to a new user with very few labeled repetitions.

![LE-Myo framework](docs/architecture.png)

---

## Contents

1. [Repository structure](#1-repository-structure)
2. [Installation](#2-installation)
3. [Datasets](#3-datasets)
4. [Preprocessing and normalization](#4-preprocessing-and-normalization)
5. [Intra-subject training](#5-intra-subject-training)
6. [Personalization of a new user](#6-personalization-of-a-new-user)
7. [Inference](#7-inference)
8. [Cross-session evaluation (DB6)](#8-cross-session-evaluation-db6)
9. [Additional analyses](#9-additional-analyses)
10. [Reference results](#10-reference-results)

---

## 1. Repository structure

```
LE-Myo/
├── lemyo/                         # library
│   ├── model.py                   #   recognition network (encoders, fusion, heads)
│   ├── engine.py                  #   training loop, prediction, AdaBN, majority vote
│   └── data.py                    #   dataset constants and HDF5 loading
├── preprocessing/
│   ├── preprocess_ninapro.py      # DB2, DB3, DB7: .mat -> filtered, normalized 200-ms windows
│   ├── preprocess_db6.py          # DB6 (cross-session evaluation)
│   └── make_synthetic_data.py     # tiny random dataset for the installation test
├── data/                          # put the NinaPro databases here (see data/README.md)
├── models/                        # trained models are saved here (see models/README.md)
├── training/
│   ├── pretrain_population.py     # population (multi-subject) pre-training
│   └── train_subject.py           # per-participant training, calibration and self-training
├── inference/
│   └── predict.py                 # recognition with a saved model (all inference modes)
├── analysis/
│   ├── td_lda_baseline.py         # handcrafted TD features + LDA reference
│   ├── zero_shot_common_classes.py  # zero-shot / AdaBN on the 40 classes shared by DB7 and DB2
│   ├── per_gesture.py             # per-exercise and per-gesture accuracy
│   ├── rest_context.py            # gesture information in the rest periods
│   ├── inference_cost.py          # parameters, FLOPs and CPU latency
│   └── compare.py                 # paired Wilcoxon tests, bootstrap CIs, Holm correction
├── scripts/                       # complete pipelines (see the sections below)
└── docs/architecture.{png,pdf}
```

All Python scripts are run from the repository root (`python training/train_subject.py ...`) and
document every option with `--help`.

---

## 2. Installation

```bash
git clone https://github.com/CASALab-Unisa/LE-Myo.git
cd LE-Myo
conda create -n lemyo python=3.11 -y && conda activate lemyo
pip install torch          # choose the command for your CUDA version at https://pytorch.org
pip install -r requirements.txt
```

Check the installation on a tiny synthetic dataset (CPU, a few minutes, no download):

```bash
bash scripts/quick_test.sh        # ends with "QUICK TEST PASSED"
```

A GPU is recommended for real experiments. On CPU, the scripts accept `EPOCHS=5` for a quick try.

---

## 3. Datasets

The NinaPro databases are not redistributed here. Download them from the official site,
**<https://ninapro.hevs.ch/>** (free registration), as the per-participant `.zip` archives, and
cite the corresponding papers.

| Database | Participants used | Classes | Exercises | Signals used | Role in the paper |
|---|---|---|---|---|---|
| **DB7** | 20 able-bodied (`s1`–`s20`; the amputees `s21`, `s22` are not used) | 40 | B, C | sEMG, ACC, CyberGlove (training only) | main evaluation |
| **DB2** | 40 able-bodied | 49 | B, C, D | sEMG, ACC, CyberGlove (training only) | main evaluation, source population for DB3 |
| **DB3** | 11 with transradial amputation | 49 | B, C, D | sEMG, ACC, CyberGlove (training only) | personalization in amputees |
| DB6 (optional) | 10 able-bodied, 10 sessions over 5 days | 7 grasps | – | sEMG, ACC | cross-session evaluation |

All databases are recorded at 2 kHz with 12 Delsys Trigno sensors (8 around the forearm, 2 on the
finger flexor/extensor, 2 on biceps/triceps), each with a 3-axis accelerometer (36 ACC channels).
To start, DB7 participant 1 is enough (`scripts/demo_db7.sh`).

Unpack the archives into the **`data/` folder of the repository** (default of all scripts):

```bash
bash scripts/unpack_ninapro.sh DB7 ~/Downloads/db7      # folder containing the downloaded .zip files
bash scripts/unpack_ninapro.sh DB2 ~/Downloads/db2
bash scripts/unpack_ninapro.sh DB3 ~/Downloads/db3
bash scripts/unpack_ninapro.sh DB6 ~/Downloads/db6      # optional
```

```
data/
├── Ninapro_DB7/Subject_<j>/S<j>_E1_A1.mat, S<j>_E2_A1.mat
├── Ninapro_DB2/DB2_s<j>/S<j>_E1_A1.mat, S<j>_E2_A1.mat, S<j>_E3_A1.mat
├── Ninapro_DB3/DB3_s<j>/S<j>_E1_A1.mat, S<j>_E2_A1.mat, S<j>_E3_A1.mat
└── Ninapro_DB6/DB6_s<j>_a/, DB6_s<j>_b/       (S<j>_D<d>_T<t>.mat)
```

The preprocessing also finds the `.mat` files if the archives add an extra folder level.
To keep the data elsewhere (e.g. on another disk), set `DATA=/path/to/folder` for the shell
scripts or `--data-root /path/to/folder` for the Python scripts (or the `LEMYO_DATA` environment
variable).

---

## 4. Preprocessing and normalization

```bash
bash scripts/preprocess_all.sh              # DB7, DB2, DB3  (add DB6 to the list if needed)
# equivalent to, for each database:
python preprocessing/preprocess_ninapro.py --dataset DB7     # -> data/DB7_400_100_normx/
python preprocessing/preprocess_db6.py                       # -> data/DB6_400_100_{normx,all}/
```

Processing of each participant:

1. The exercises are concatenated and signals and annotations truncated to a common length.
2. **sEMG filtering:** Butterworth band-pass, order 4, 10–500 Hz, forward-backward (`filtfilt`),
   applied to the whole recording at 2 kHz without resampling.
3. **Executions:** identified from the refined annotations `restimulus` and `rerepetition`; rest is excluded.
4. **sEMG normalization:** each channel is standardized **within each gesture execution**,
   x̃(t) = (x(t) − μ) / σ, with the execution mean and standard deviation. Zero-variance channels
   (the two missing electrodes of two DB3 participants) become zeros.
5. **ACC:** kept raw, without filtering or normalization.
6. **Split:** repetitions 1, 3, 4, 6 → `Train`, repetitions 2, 5 → `Test`.
7. **Windows:** for each gesture, the training and test repetitions are concatenated separately and
   cut into 200-ms windows (400 samples) with a 50-ms stride (100 samples): sEMG (400 × 12),
   ACC (400 × 36). A window spanning two executions is assigned to the repetition of its first sample.
8. **CyberGlove** (`--extra glove`, default): stored raw; during training it is standardized per
   channel with the participant's training-window statistics, ignoring missing values (e.g. DB2
   exercise D, which has no glove recording).

Output: `data/<DB>_400_100_normx/{EMG,ACC,GLOVE}{Train,Test}/s<j>.h5`, each file containing the
windows, `Label` (1-based gesture) and `Rep` (repetition).

Variants used in the robustness analyses (each writes a separate folder, used with `--data-suffix`):

| Variant | Option | Folder suffix |
|---|---|---|
| fixed sEMG statistics from all training repetitions | `--emg-norm fixed` | `_fixnormx` |
| fixed sEMG statistics from the labeled repetition only | `--emg-norm fixed --norm-reps 1` | `_fixnorm-r1x` |
| rest-referenced ACC | `--acc-ref rest` | `_normxr` |
| DB2 exercises B and C only (40 classes) | `--exercises 1,2` | `_normx_ex12` |
| mean-centered ACC (MC-ACC) | `--demean acc` at training time | – |

---

## 5. Intra-subject training

Complete framework: population pre-training on the training repetitions of
all participants of the database, then one model per participant with auxiliary heads, kinematic
regression and distillation. Paper results are the mean over seeds 123, 7 and 11.

```bash
bash scripts/run_intra.sh DB7           # also DB2, DB3; SEEDS="123" for one seed
```

The two steps of the script:

```bash
python training/pretrain_population.py --dataset DB7 --out models/population/DB7_pre.pt
python training/train_subject.py --dataset DB7 --subjects all \
       --pretrain-from models/population/DB7_pre.pt --kin-target glove --distill glove --seed 123 \
       --save-model models/DB7_intra_seed123 --save-preds preds/DB7_intra_seed123 \
       --out results/DB7_intra_seed123.csv
```

Defaults follow the paper: Adam (lr 10⁻³, ε 10⁻⁷), cosine annealing, 40 epochs and batch 64 per
participant (20 epochs and batch 256 for pre-training), final-epoch weights, no validation split,
no augmentation. Each run writes one CSV row per participant:
`subject, accuracy, macro_f1, epochs, seconds, accuracy_vote, macro_f1_vote`
(`accuracy_vote` = execution-level accuracy by majority vote).

**Ablations**:

| Configuration | Change to the command above |
|---|---|
| without auxiliary supervision and averaging | `--no-aux` (pre-train with `--no-aux` too) |
| without privileged supervision | drop `--kin-target glove --distill glove` |
| regression only / distillation only | keep only `--kin-target glove` / only `--distill glove` |
| without population initialization | drop `--pretrain-from` |
| early-stopping protocol | `--schedule plateau --val-frac 0.2 --epochs 100` |
| other input modalities | `--modalities emg,acc,glove` (or `gyro`, `mag`) with `--extra glove,gyro,mag` data |
| mean-centered ACC | `--demean acc` |

---

## 6. Personalization of a new user

The target participants are excluded from pre-training: DB7 and DB2 are split into five fixed
folds (DB7 fold *k*: participants 4k+1 … 4k+4; DB2: 8k+1 … 8k+8). Each target is calibrated with
*B* labeled repetitions per gesture; self-training uses the remaining training repetitions without
their labels; evaluation is always on repetitions 2 and 5.

| *B* | Labeled | Unlabeled (self-training) | Test |
|---|---|---|---|
| 1 | 1 | 3, 4, 6 | 2, 5 |
| 2 | 1, 3 | 4, 6 | 2, 5 |
| 3 | 1, 3, 4 | 6 | 2, 5 |
| 4 | 1, 3, 4, 6 | – | 2, 5 |

```bash
bash scripts/run_personalization.sh DB7 1          # 5 folds, FT and FT + ST
bash scripts/run_personalization.sh DB2 2
INIT=DB2 bash scripts/run_personalization.sh DB3 1  # INIT: scratch | DB2 | DB3 | DB2DB3
```

Single commands, e.g. DB7 fold 0 with *B* = 1:

```bash
python training/pretrain_population.py --dataset DB7 --subjects 5-20 --out models/population/DB7_pre_fold0.pt
# supervised full fine-tuning (FT)
python training/train_subject.py --dataset DB7 --subjects 1-4 \
       --pretrain-from models/population/DB7_pre_fold0.pt --train-reps 1 --out results/DB7_B1_FT.csv
# FT + self-training: 2 rounds, confidence >= 0.9, model re-initialized from the checkpoint each round
python training/train_subject.py --dataset DB7 --subjects 1-4 \
       --pretrain-from models/population/DB7_pre_fold0.pt --train-reps 1 --self-train 2 \
       --save-model models/DB7_B1_ST --out results/DB7_B1_ST.csv
```

Personalization strategies (options of `train_subject.py`):

| Strategy | Option |
|---|---|
| full fine-tuning (default) | `--calib-mode full` |
| zero-shot | `--calib-mode none` |
| AdaBN | `--calib-mode none --adabn` |
| linear probe | `--calib-mode head` |
| BatchNorm + heads | `--calib-mode bn` |
| fusion + heads / embedding / last-block / penultimate-block adaptation | `--calib-mode fusion` / `emb` / `last` / `last2` |
| first block + fusion + heads / first block + heads | `--calib-mode first` / `firstonly` |
| prototypes / LDA on frozen representations | `--calib-mode proto` / `lda` |
| self-training | `--self-train 2 --st-thresh 0.9` (`--st-reps 3` restricts the unlabeled repetitions) |
| STDA-inspired self-training | `--self-train 3 --st-thresh 0.99 --st-consistency --st-balance` |
| MK-MMD alignment | `--mmd 1 --mmd-subjects 5-20` |
| sEMG-only network | `--modalities emg` (pre-train with `--modalities emg` too) |
| from scratch | drop `--pretrain-from` |

Pre-training variants (options of `pretrain_population.py`): other-database initialization
(`--dataset DB2` used for DB7 targets), joint databases on the 40 shared classes
(`--extra-datasets DB2 --harmonize`), kinematic pre-training (`--kin-target glove`), sequential
DB2 → DB3 (`--init-from models/population/DB2_pre.pt`), smaller source populations (`--subjects`).
`train_subject.py --harmonize` puts DB2/DB3 targets in the DB7 electrode order.

---

## 7. Inference

`train_subject.py --save-model <dir>` stores the final model of each participant (after
self-training, if enabled) as `s<j>.pt` with its settings in `s<j>.json`;
`pretrain_population.py` stores the population model in the same way (`<name>.pt` + `<name>.json`).
All models are kept in `models/`: population models in `models/population/`, per-participant
models in `models/<experiment>/` (see `models/README.md`).
`inference/predict.py` supports the following modes:

| Inference | What it uses | Command |
|---|---|---|
| **Personalized, three-head average** (paper, Eq. 3) | sEMG + ACC | `python inference/predict.py --model models/DB7_B1_sameDB_ST/s1.pt` |
| fused head only | sEMG + ACC | `... --heads fused` |
| **sEMG only** (auxiliary sEMG head) | sEMG | `... --heads emg` |
| **ACC only** (auxiliary ACC head) | ACC | `... --heads acc` |
| **Zero-shot** with the population model, no calibration | sEMG + ACC | `python inference/predict.py --model models/population/DB7_pre_fold0.pt --subject 1` |
| **AdaBN**: population model + BatchNorm statistics of the new user, no labels | sEMG + ACC, unlabeled data | `... --subject 1 --adabn` |
| **Execution-level decision**: majority vote over the windows of each execution | any of the above | reported automatically when execution indices are available |

With NinaPro input the windows are read from `data/` (`--data-root` for another folder): by default
the test repetitions 2 and 5 of the model's participant (`--split Train` for the training repetitions). Example output:

```
model models/DB7_B1_sameDB_ST/s1.pt (DB7, 40 classes, inputs emg+acc), decision: mean
windows: ...
window accuracy:    ...
macro-F1:           ...
execution accuracy: ...  (majority vote)
  head fused  ...
  head emg    ...
  head acc    ...
```

All models of a folder at once (writes `<folder>/inference_<heads>.csv`):

```bash
bash scripts/run_inference.sh models/DB7_intra_seed123
HEADS=emg bash scripts/run_inference.sh models/DB7_intra_seed123
```

**Your own recordings.** Follow the preprocessing explained in the paper (2 kHz, band-pass 10–500 Hz, per-execution
z-score of the sEMG, raw ACC, 400-sample windows) and save an `.npz` with `emg` (N, 400, 12) and/or
`acc` (N, 400, 36); optional `y` (0-based labels) and `rep` (execution index of each window):

```bash
python inference/predict.py --model models/DB7_B1_sameDB_ST/s1.pt --windows my_windows.npz --out pred.npz
python inference/predict.py --model models/DB7_B1_sameDB_ST/s1.pt --windows my_windows.npz --heads emg
python inference/predict.py --model models/population/DB7_pre.pt --windows my_windows.npz --adabn --adapt-windows my_unlabeled.npz
```

`pred.npz` contains `probs` (N, classes), `pred` (0-based; NinaPro label = `pred` + 1), the
probabilities of each head and `y` when available. The CyberGlove is never needed at inference.
Note that the per-execution normalization and the zero-phase filter use whole executions, so this
inference is offline.

---

## 8. Cross-session evaluation (DB6)

Leave-one-subject-out pre-training on all sessions of the other nine participants, calibration on
session 1 (*B* = 1: repetition 1; *B* = 2: repetitions 1 and 3), FT and FT + ST, evaluation on the
same session (repetitions 2, 5, 7–12) and on the nine later sessions without further adaptation:

```bash
bash scripts/preprocess_all.sh DB6
bash scripts/run_cross_session.sh 1
```

---

## 9. Additional analyses

| Analysis | Command |
|---|---|
| TD + LDA reference (U: sEMG; M: sEMG + ACC) | `python analysis/td_lda_baseline.py --dataset DB7 --reps 1 --modalities emg,acc --out results/DB7_tdlda_M_B1.csv` |
| zero-shot / AdaBN on the 40 shared classes, joint or single-database sources, subject-adversarial | `python analysis/zero_shot_common_classes.py --fold 0 --train-ds DB7,DB2 [--adversarial] --out results/zs_f0.csv` |
| accuracy per repetition (within-session temporal variability) | `train_subject.py ... --eval-per-rep` (writes `<out>_perrep.csv`) |
| per-exercise and per-gesture accuracy | `python analysis/per_gesture.py preds/DB7_intra_seed123 --out results/per_gesture.csv` |
| next-gesture information in the rest periods | `python analysis/rest_context.py` |
| parameters, FLOPs, CPU latency | `python analysis/inference_cost.py --classes 49 --threads 1` |
| paired statistics (Wilcoxon, bootstrap CI, Holm) | `python analysis/compare.py results/DB7_B1_sameDB_ST.csv:results/DB7_B1_sameDB_FT.csv` |

---

## 10. Reference results

Window-level accuracy (%) reported in the paper, mean across participants.

| Setting | DB7 | DB2 | DB3 |
|---|---|---|---|
| Intra-subject, complete framework (3 seeds) | 98.34 ± 0.92 | 97.75 ± 1.32 | 84.92 ± 10.29 |
| New user, *B* = 1, FT | 84.58 | 80.29 | 57.50 (DB2 init.) |
| New user, *B* = 1, FT + self-training | 87.90 | 84.54 | 61.69 (DB2 init.) |
| New user, *B* = 2, FT | 94.26 | 92.28 | 75.15 (DB2 init.) |
| New user, *B* = 2, FT + self-training | 95.79 | 94.29 | 77.43 (DB2 init.) |

The network has 0.83 M parameters and 0.053 GFLOPs per window. GPU kernels are not fully
deterministic, so re-runs with the same seed can differ by a few hundredths of a point.

---

## Citation

If you use this code, please cite the paper (the BibTeX entry will be added on publication).
