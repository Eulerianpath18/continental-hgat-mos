# Continental HGAT for weather forecast post-processing

**Physically informed, heterogeneous graph attention for numerical weather prediction (NWP) correction.**

A research implementation integrating surface weather observations, Global Forecast System (GFS) atmospheric fields and GOES satellite imagery to correct High-Resolution Rapid Refresh (HRRR) forecasts. The architecture combines modality-specific MLP/CNN encoders, pressure-coordinate atmospheric trajectories, stochastic transport features, multiscale graph cross-attention and experimental temporal attention.

The technical report is located in /docs.

**Research status:** v4 and v5.1 completed; v5.2 training in progress; v5.3 implemented and locally tested. Results snapshot: 2026-12-09. The independent 2025 test partition has not been evaluated.

![Architecture of the multiscale and experimental temporal model](docs/figures/architecture.svg)

## Key results

The best completed model reduced 2024 validation RMSE from **2.14795°C to 1.71875°C (19.98%)** for 2-m air temperature over four lead times. These are retrospective, single-seed validation results, not independent test results or operational forecast guarantees.

| Model | Epoch budget | Best validation RMSE (°C) |
|---|---:|---:|
| Raw HRRR | — | 2.14795 |
| Linear MOS | — | 2.03758 |
| MLP | 24 | 1.84430 |
| Residual MLP | 24 | 1.80153 |
| Geographical GAT | 12 | 1.76924 |
| v4 transport GAT | 12 | 1.75184 |
| **v4 transport GAT** | **24** | **1.71875** |
| v5.1 residual GAT | 12 | 1.72438 |
| v5.2 multiscale GAT | 4 completed of 12 | 1.76500 (preliminary) |
| v5.3 temporal HGAT | — | Not evaluated |

![Validation RMSE of completed experiments](docs/figures/validation_rmse.svg)

![Matched-epoch validation learning curves](docs/figures/learning_curves.svg)

The 12-epoch residual GAT outperformed the original GAT at all 12 matched epochs; its best RMSE was 1.57% lower than the original best within that budget. The residual MLP improved over its matched CPU control by 2.35%. Multiscale attention outperformed the residual GAT in the first four matched epochs, but that run is unfinished. See [results and evaluation caveats](results/README.md) and the supplied CSV tables.

## Scientific formulation

For target station $i$, initialization $t$ and lead $h$, the model estimates the residual $T_i^{obs}(t+h)-T_i^{HRRR}(t,h)$. Its forecast is

$$\widehat T_i(t,h)=T_i^{HRRR}(t,h)+f_\theta(\mathcal X_t,i,h).$$

For each modality and attention head, the source score combines meteorological compatibility with learned geographical/transport bias:

$$s_{ij}=q_i^\top k_j/\sqrt{d_h}+b_\theta(e_{ij}).$$

v5.2 partitions source nodes into disjoint local, regional and continental distance bands. Its effective attention weights are a product of the learned scale allocation and within-band attention:

$$A_{ij}=\beta_{i,s(j)}\,\operatorname{softmax}_{j\in\mathcal N_i^{s(j)}}(s_{ij}).$$

v5.3 adds node-level attention over exact 6-, 12- and 24-hour histories for station and GFS predictors. It retains the current embedding through a gated residual connection. It is factorized spatial/temporal attention, not a fully joint target-dependent source-time kernel.

The transport features are derived from backward RK4 integration through forecast winds at fixed pressure and in three-dimensional pressure coordinates, plus heuristic stochastic horizontal dispersion. They inform learned attention scores; they do not impose a hard PDE or conservation constraint.

Read the [architecture and mathematics](docs/architecture.md) for implementation details and [data and reproducibility](docs/data_pipeline.md) for the temporal contract and dataset limitations.

## Data scale and split

| Component | Production design |
|---|---|
| Target stations | 500 CONUS sites |
| Surface observation nodes | 5,000 (including targets) |
| GFS context | 10,000 horizontal nodes, 26 predictors |
| GOES | ABI bands 8, 10, 13; nominal 4 km; 1,500 × 2,000 mosaic |
| Forecast leads | 6, 12, 24, 48 h from HRRR initialization |
| Train | 2021–2023: 4,351 cycles / 8,637,735 labels |
| Validation | 2024: 1,454 cycles / 2,852,151 labels |
| Locked test | 2025: 1,429 cycles / 2,761,694 labels (not scored) |

## Quick start (CPU, offline after dependencies are installed)

Python 3.12 recommended. From this repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows Command Prompt: .venv\Scripts\activate.bat
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-core.txt
python scripts/demo.py --version v52_multiscale
python scripts/demo.py --version v53_temporal
```

Each demo generates a tiny **synthetic** dataset, runs model tests, trains for one epoch, resumes to epoch two and checks completion. No weather archive, GPU, credentials or cluster is needed. Synthetic scores are not scientific results. Use `--output new_demo_directory` to retain generated snapshots and checkpoints. The default uses a temporary directory.

## Training with prepared weather snapshots

The public repository preserves the experiment implementations instead of refactoring the neural code into a new, unvalidated API. See [data schema and reproducibility](docs/data_pipeline.md) before attempting production training. Given a compatible, audited v5.1 prepared data directory and an appropriate PyTorch CUDA installation:

```bash
python v52_multiscale/train.py --data /path/to/prepared --output /path/to/new_run \
  --device cuda --bf16 --model gat --epochs 12 --target-sample 500 \
  --batch-size 1 --val-fraction 1 --transport-mode dispersion --seed 42
```

For v5.3, use `v53_temporal/train.py` and a different output directory. Resume the same architecture using `--resume`. The original v4 trainer is at `train.py`. Never resume checkpoints across different architectures or datasets. For ARC/Slurm-specific examples see [HPC notes](docs/hpc.md).

**Reproducibility scope:** the available source archives contain the core acquisition, preparation, model, training, evaluation and residual/temporal code. The exact live production station-selection/recovery scripts, frozen station manifests, weather snapshots, checkpoints and per-case predictions are not included. The original acquisition configuration is not a substitute for those missing artifacts. A fresh full-data run is therefore not guaranteed to reproduce the reported numbers. The reported metrics are transcribed from the project's ARC training outputs, not recomputed in this release.

## Repository layout

```text
model.py, train.py, data.py     # v4 / v5.1 single-scale model and trainer
transport.py, sources.py       # physical trajectories, GRIB / satellite inputs
stations.py, pipeline.py       # archived acquisition and preparation pipeline
build_residual_v51.py          # historical residual feature construction
v52_multiscale/                # isolated multiscale model, trainer, tests
v53_temporal/                  # isolated temporal model, trainer, tests
scripts/demo.py                # offline smoke training and checkpoint resume
configs/, slurm/               # experiment configs and archived ARC launchers
tests/                         # original numerical and pipeline tests
results/                       # reported validation metrics (CSV)
docs/                          # methods, reproducibility, figures and HPC notes
.github/workflows/ci.yml       # CPU synthetic-test workflow
```

## Limitations and next steps

- The historical archive publication times are nominal assumptions, not independently verified availability timestamps. Some recovered auxiliary station QC remains provisional.
- All reported metrics are from one seed on 2024 validation. Repeated epoch observations are correlated; they do not constitute independent significance tests. Different GPU types may alter numerical trajectories.
- Dense cross-attention is still computationally expensive. No source-to-source message passing, explicit conservation constraint, or full joint spatiotemporal operator is implemented.
- Future work: temporal satellite encoding, richer physical predictors, multivariate forecast correction, and probabilistic convective hazard forecasts. Severe-weather prediction is a research direction, not a delivered capability.

## Citation and permissions

This is ongoing independent research, not an official product of NOAA or the University of Calgary. See [citation metadata](CITATION.cff) and [release permissions](LICENSE-NOTICE.md). No meteorological datasets, trained weights or private cluster logs are distributed here.
