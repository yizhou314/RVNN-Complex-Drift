# Do Unconstrained Real-Valued Convolutional Neural Networks Drift Toward Complex Structure?
Code and LaTeX source for the paper of the same title, written as the final project for CS 680 at the University of Waterloo (Fall 2026). The paper itself is [`RVNN Complex Drift.pdf`](RVNN%20Complex%20Drift.pdf).

Yi Zhou

A complex-valued CNN (CVNN) can be viewed as a real-valued CNN (RVNN) whose $2\times2$ weight blocks are constrained to the complex-linear subspace $S = \operatorname{span}\{I, J\}$. This repository trains a CVNN and an unconstrained RVNN on CIFAR-10 lifted to complex values with Gabor filters, and measures whether, and why, the RVNN's weights drift toward $S$. Drift is measured layer by layer with the gauge-fixed layer complex-linearity $\mathcal{L}_{\mathrm{gf}}$, relative to each network's own initialization.

## Contents

| File | Description |
|---|---|
| `RVNN_Complex_Drift_Code.ipynb` | The full pipeline: input lift, models, sanity checks, training (Part A), and the weight analysis that produces every result, table and figure in the paper (Part B). |
| `RVNN Complex Drift.pdf` | The paper. |
| `LaTeX code/` | The LaTeX source of the paper, and the tables and figures it includes (see [The paper](#the-paper)). |
| `README.md` | This file. |

Everything is contained in the single notebook, and each of its sections states which section, table or figure of the paper it implements. We assume throughout that the paper is read alongside the notebook, since the notation ($S$, $E_1,\dots,E_4$, $f$, $\mathcal{L}$, $\mathcal{L}_{\mathrm{gf}}$, $\kappa_\ell$, $\Delta W$) and the hypotheses are exactly those of the paper.

## Correspondence with the paper

| Paper | Notebook |
|---|---|
| Section 3.1 (CVNNs as constrained RVNNs), Section 3.3 (network components) | Part A: *Layers*, *Model* |
| Sections 3.2 and 3.4 (complex-linearity and gauge-fixing), Appendix A | Part B: *Metric functions* |
| Sections 5.1–5.2 (data, complex lift, input conditions) | Part A: *Input pipeline*, *Data* |
| Sections 5.3–5.4 (architecture, training), Appendix B | Part A: *Configuration*, *Training*, *Sweep* |
| Section 6, opening paragraph (gauge-fixing check, values at initialization) | Part B: 1. *Gauge-fixing validation* |
| Table 1, Section 6.1 | Part B: 7. *Accuracy and sensitivity to phase rotation* |
| Tables 2 and 3, Figure 1, Section 6.2 | Part B: 3–4 (compact tables), 6. *Figures* |
| Figure 2, Section 6.3 | Part B: 5. *Hypothesis summary*, 6. *Figures* |

## Requirements

- Python 3.10 or newer (developed with Python 3.11)
- PyTorch 2.x and torchvision
- NumPy, pandas (1.4 or newer), matplotlib and jinja2 (needed by pandas for the styled tables)
- A CUDA GPU is strongly recommended for training; the analysis alone also runs on a CPU.

Installation, from inside the environment used by the notebook's kernel:

```bash
pip install torch torchvision numpy pandas matplotlib jinja2 jupyter
```

If the notebook reports `ModuleNotFoundError` for a package that is installed, the kernel is likely using a different environment. In that case, run `%pip install <package>` in a notebook cell and restart the kernel.

CIFAR-10 is downloaded automatically into `data/` the first time training is run (about 170 MB).

## Folder layout

The notebook uses paths relative to its own folder, so it must be placed next to `data/` and `runs/`:

```
.
├── RVNN_Complex_Drift_Code.ipynb
├── README.md
├── RVNN Complex Drift.pdf      # the paper
├── LaTeX code/                 # the LaTeX source of the paper (see below)
├── data/                       # CIFAR-10 (downloaded on first use)
├── runs/                       # training output, one folder per run
│   └── <condition>/<model>/seed<k>/
│       ├── config.json         # the settings of the run and its parameter counts
│       ├── metrics.jsonl       # one line of training and test statistics per epoch
│       └── ckpt/epoch_XXX.pt   # weights at epochs 0, 1, 2, 5, 10, 20, 30, 40 and 60
└── analysis_results/           # written by Part B
    ├── *.csv, table_*.tex
    └── figures/*.pdf, figures/*.png
```

Here `<condition>` is one of `gabor`, `phase_aug` or `null`, `<model>` is `rvnn` or `cvnn`, and epoch 0 is the initialization $W_0$.

## How to run

### Training from scratch

1. Open the notebook from the folder above and run every cell from the top.
2. In the *Sweep* section, set `RUN_SWEEP = True`. It is `False` by default, so that running the whole notebook does not start training by accident.
3. The sweep trains 12 networks (4 configurations × 3 seeds, 60 epochs each), which takes about a day on a 4 GB GPU (roughly 90 seconds per epoch). If it is interrupted, simply run the cell again: runs whose final checkpoint exists are skipped, and an unfinished run restarts from the beginning.
4. Run Part B to produce the results.

| Runs | Condition | Network | Purpose |
|---|---|---|---|
| 3 | `gabor` | RVNN | Hypothesis 1 (main result) |
| 3 | `gabor` | CVNN | Reference |
| 3 | `phase_aug` | RVNN | Hypothesis 2 (random global phase rotation during training) |
| 3 | `null` | RVNN | Hypothesis 3 (broken quadrature control) |

The seeds are 42, 67 and 420.

### Analysis only (training already finished)

1. Run every cell of Part A from the top down to and including *Sanity checks*. These cells only define code and take a few seconds; every check should print `ok`.
2. Skip *Single run* and *Sweep*.
3. Run all of Part B. Note that the analysis only reads the saved checkpoints, and gauge-fixing is deterministic, so rerunning Part B always reproduces the same numbers.

### Quick end-to-end test

Setting `FAKE_DATA = True` in *Configuration* replaces CIFAR-10 with random images, and *Single run* then trains a tiny network for a few epochs into `runs_smoke/`. This only checks that the code runs; the results are meaningless.

## The paper

The compiled paper, `RVNN Complex Drift.pdf`, is in the top folder of the repository. The `LaTeX code/` folder contains everything needed to rebuild it:

```
LaTeX code/
├── RVNN Complex Drift.tex               # LaTeX source
├── project.sty                          # page style (the CS 680 course template, based on the NeurIPS style)
├── references.bib                       # bibliography
├── table_accuracy.tex                   # Table 1
├── Rise and Gap Closed.tex              # Table 2
├── Label Consistency and Update.tex     # Table 3
└── fig/
    ├── fig_lgf_trajectory.pdf           # Figure 1
    └── fig_rise_by_layer.pdf            # Figure 2
```

### Building the PDF

The bibliography uses `biblatex` with the Biber backend, so the paper is built in four steps from inside `LaTeX code/`:

```bash
pdflatex "RVNN Complex Drift.tex"
biber "RVNN Complex Drift"
pdflatex "RVNN Complex Drift.tex"
pdflatex "RVNN Complex Drift.tex"
```

In an editor such as TeXworks, TeXstudio or Overleaf, this is pdfLaTeX, then Biber, then pdfLaTeX twice. The PDF is written to `LaTeX code/`; to update the copy in the top folder, move it there. Any standard TeX distribution (TeX Live, MiKTeX or MacTeX) has every package the paper uses.

If the build stops with an error such as *File ended while scanning use of …* or *Runaway argument*, a previous build was interrupted and left a broken auxiliary file. Delete the `.aux`, `.bbl`, `.bcf`, `.blg`, `.out` and `.run.xml` files and build again.

### Updating the tables and figures

The three table files and the two figures are produced by Part B of the notebook, which writes them to `analysis_results/` and `analysis_results/figures/`. After rerunning the analysis, copy them into `LaTeX code/` (the tables) and `LaTeX code/fig/` (the figures) and rebuild the PDF. The file names are the same, so the LaTeX source does not need to change.

## Settings

All training settings are in the `CONFIG` dictionary in *Configuration*:

| Setting | Value |
|---|---|
| Optimizer | SGD, momentum 0.9, weight decay $5\times10^{-4}$ |
| Learning rate | Peak 0.02, linear warm-up over 2 epochs, then cosine decay |
| Batch size, epochs | 128, 60 |
| Gradient clipping | Norm 5 |
| Architecture | Six $3\times3$ convolutions with 64, 64, 128, 128, 256, 256 complex channels, modReLU, $2\times2$ average pooling after layers 2, 4 and 6, magnitude classifier |
| Initialization | Variance $1.4/\text{fan-in}$ per real entry in both networks; modReLU bias $-0.1$ |
| Input | 4 orientations × 2 wavelengths of $11\times11$ Gabor filters on each colour channel, giving 24 complex channels scaled to $\mathbb{E}\lvert z\rvert^2 = 1$ |

Any setting can be overridden for a single run, e.g. `train_run("rvnn", "gabor", seed=0, lr=0.01)`.

## Outputs of Part B

| File | Contents |
|---|---|
| `weight_metrics.csv` | $\mathcal{L}$, $\mathcal{L}_{\mathrm{gf}}$ and $\kappa_\ell$ for every run, saved epoch and layer |
| `delta_metrics.csv` | $\mathcal{L}_{\mathrm{gf}}(\Delta W)$ and $\kappa_\ell(\Delta W)$ for every run and layer |
| `per_run_by_layer.csv` | For every run and layer: initial and final $\mathcal{L}_{\mathrm{gf}}$, the rise, the percentage of the gap closed, $\kappa_\ell$ and the $\Delta W$ metrics |
| `summary_by_layer.csv` | The same quantities as the mean, standard deviation and count over seeds |
| `accuracy.csv` | Test accuracy with and without a random phase rotation of the input |
| `table_accuracy.tex` | Table 1 of the paper |
| `Rise and Gap Closed.tex` | Table 2 of the paper |
| `Label Consistency and Update.tex` | Table 3 of the paper |
| `table_weight_metrics.tex` | The full per-network, per-layer table (not used in the paper) |
| `figures/fig_lgf_trajectory` | Figure 1 of the paper: $\mathcal{L}_{\mathrm{gf}}$ over training, one panel per layer |
| `figures/fig_rise_by_layer` | Figure 2 of the paper: the rise per layer and condition |
| `figures/fig_delta_w` | $\mathcal{L}_{\mathrm{gf}}(\Delta W)$ per layer and condition (not used in the paper) |

The `.tex` tables are included with `\input{...}` and require `\usepackage{booktabs}`.

## Expected results

To check a reproduction, the following values (mean ± standard deviation over the three seeds, from Tables 1 and 2 of the paper) should be obtained:

| Network | Test accuracy | Accuracy, phase-rotated input | Layer-1 rise of $\mathcal{L}_{\mathrm{gf}}$ |
|---|---|---|---|
| RVNN, Gabor | 0.816 ± 0.001 | 0.592 ± 0.009 | 0.0702 ± 0.0077 |
| CVNN, Gabor | 0.801 ± 0.002 | 0.801 ± 0.002 (invariant) | 0 (always complex-linear) |
| RVNN, phase-rotation augmentation | 0.775 ± 0.003 | 0.776 ± 0.002 | 0.1009 ± 0.0137 |
| RVNN, broken quadrature | 0.816 ± 0.002 | 0.500 ± 0.010 | 0.0050 ± 0.0011 |

Exact values can differ slightly across GPUs and library versions unless `deterministic=True` is set, and even then only repeatability on the same machine is expected.

## Troubleshooting

- **Finished runs are trained again.** The check for finished runs uses relative paths. If the notebook is opened from a different folder, it does not find `runs/` and starts training in the new folder. Interrupt the kernel and check `os.getcwd()`.
- **Training hangs at the start of an epoch.** Set `num_workers=0` in `CONFIG` (common on Windows and macOS).
- **`NameError` in Part B.** The cells of Part A up to *Sanity checks* have not been run in the current kernel session.
- **"0 complete runs" in *Loading runs*.** `RUNS_DIR` does not point to the folder containing the runs.
