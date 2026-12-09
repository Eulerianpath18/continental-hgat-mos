> Archived development instructions. See the root README for the current experiment status and `docs/hpc.md` for portability limitations.

# v5.2 — Multiscale HGAT (development)

Extract this directory into `~/continental_mos_arc` without changing the existing files. The copied v4 trainer/data/common modules are isolated; only the local model and trainer are modified. No new weather data are downloaded. The source dataset is `~/cmos_v5_residual/prepared` (read only), and all runs have separate names. The 2025 test path is blocked in the new trainer. `upstream.sha256` checks the live original model/trainer/data against the archived v4 reference before ARC benchmarks/training. If a checksum differs, stop and reconcile the source before proceeding.

## Attention
Each modality retains its original Q/K/V, 19 edge channels, transport mode, CNN, missingness handling and cross-modality fusion. Distances in km form disjoint annuli:

- station: [0,50], (50,500], (500,infinity)
- GFS and GOES: [0,150], (150,750], (750,infinity)

Coarser bands accommodate the grid/patch sampling. These are experimental hyperparameters, not established optimal scales. Per-head softmax is independent within each band. A linear scale gate consumes the projected target query and log1p counts of valid sources by scale. It is initialized to equal mass on nonempty bands, masks empty bands, and shares value projections across scales. Effective node weights sum to one if any source is present and zero otherwise. Existing attention diagnostics report effective weights; scale masses can be obtained by summing them in their respective annuli. All bands retain transport-conditioned scores. This is dense multiscale attention, not sparse routing, and does not introduce temporal encoding. Adds 2,448 parameters for embedding=64, heads=4, 3 modalities. The separate trainer records model configuration and local code hashes in checkpoint identity. Old model checkpoints cannot be resumed directly.

## Tests and benchmark
Local CPU tests passed with PyTorch 2.10.0: `smoke_test.py`, `test_multiscale.py`, and a tiny synthetic dispersion training/resume run (1 to 2 epochs). No production GPU execution has been done. On ARC, submit the paired 30-step benchmark from the repository root using `sbatch v52_multiscale/benchmark.sbatch`. It checks archived source compatibility, residual dataset metadata and synthetic unit tests, then benchmarks both models on one GPU using the same 500 targets and seed. The benchmark includes data loading, startup and training updates; it is not an isolated kernel timing or a skill test. CUDA memory reported is peak allocated, not reserved/total. The job requests 64 GiB host memory to give the additional masking operations headroom. Inspect Slurm MaxRSS separately. Benchmark outputs are unique to the job. No skill conclusion can be drawn from 30 batches.

The separate `train.sbatch` is provided for subsequent fresh training after the benchmark, using the same dispersion features, residual dataset and 12-epoch budget as v5.1. Do not start long runs until the benchmark is reviewed. Geographical GAT remains frozen. Test evaluation, full real-data training, multiple-seed uncertainty, and historical publication timestamps are unresolved.
