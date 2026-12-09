> Historical development document (November 2026). The root README and HPC notes supersede old status statements and site-specific instructions. This is retained for implementation provenance, not as a current deployment guide.

# v4 storage update

The science configuration is unchanged from v3. Use `docs/ARC_STORAGE.md` for the new home/scratch policy. Real NOAA retrieval and ARC performance remain unverified; local synthetic tests only.

# Continental MOS v3 — HRRR / GHCNh / GFS / GOES graph attention with 3-D transport

**Independent successor to the existing HRRR–GOES project.** This repository targets a 30-day ARC experiment, not a small scientific pilot. It is configured for the full spatial scale from the start. The first jobs are mandatory adapter and hardware checks, not the eventual training dataset.


## v3: transport, portable inference, and low-overhead scientific diagnostics

**Use a fresh data root and fresh training runs.** v3 has a 19-input edge MLP and reliability gate, so v2 neural checkpoints are incompatible. The old HRRR experiment is independent. Read [ARC transition/storage](docs/ARC_STORAGE.md) before transferring files or deleting anything; the audit script is read-only. Keep code, venv, processed data and logs in home; only temporary downloads and pip cache use scratch. Never empty your entire home directory or remove files from active jobs.

### Transport design and cost controls

The default `configs/full.yaml` requests the previous GFS run (t−6 h), F06, F09, ..., F54. It retrieves surface pressure and UGRD/VGRD/VVEL (omega, Pa/s) at 1000, 925, 850, 700, 500 and 300 hPa: 19 GRIB fields rather than 7, in the same nominal 17 forecast-file subsets per cycle. Preferred native 1° GFS, fallback same-cycle 0.25° sampled onto the same 1° grid (latitude 0–85°N and periodic longitude). Historical publication times remain assumed. The extra fields can substantially increase download bytes and decode time even though the number of requests is unchanged. Preflight must verify archive schema and throughput.

Both original 850/700/500-hPa isobaric RK4 and pressure-coordinate RK4 are precomputed on CPU. 3-D trajectories start at those three pressure levels at verification, then evolve horizontally and vertically (`dp/ds = omega`) with multilinear interpolation in time, latitude, longitude and pressure. 30-min steps, terrain and bounds checks at intermediate stages and endpoints. No trajectory is clipped/extrapolated. This is pressure-coordinate advection, not a boundary-layer or fully resolved turbulence model.

For dispersion, four reproducible perturbed trajectories per deterministic origin use independent horizontal Brownian increments of variance `2 D |dt|` per coordinate with D=20,000 m²/s (heuristic, not calibrated), applied after each RK4 drift step. We retain RMS great-circle spread about the deterministic endpoint, survivor fraction, and endpoint pressure. This is a backward stochastic receptor-footprint approximation, not an exact reverse-time conditional SDE or a validated dispersion model. At least two surviving members are required for spread; invalid paths are masked. The learned edge MLP uses three proximity features `exp(-rho²/(2 max(50 km, spread)²))` in dispersion mode; unavailable spread supplies zero. All modes share the same 19-input architecture. No stochastic sampling occurs in neural training or inference. The optional log prior remains disabled by default; its width is independent of stochastic spread.

| Transport mode | Inputs |
|---|---|
| `distance` | Geographical edge features only (winds can still be node inputs) |
| `constant` | Original wind-aligned edge features |
| `rk4` | Constant features + fixed-pressure backward origins |
| `3d` | Constant features + pressure-coordinate backward origins |
| `dispersion` | 3-D mode + spread-dependent proximity features |

At 7,304 cycles, 500 targets, 4 leads, and 3 initial pressures, fixed-pressure and 3-D origins, pressure, spread and survival total ~1.23 GB per copy (7 float32 values per target/lead/level). The acquisition parts and prepared snapshots duplicate this payload. No raw wind cubes or dense per-edge tensors are retained. Missing enhanced fields are not silently replaced with the isobaric fields. The existing isobaric coverage gate remains authoritative; inspect enhanced coverage (`3d_valid_pairs`, `spread_valid_pairs`, `enhanced_pairs` in `audit.json`) before drawing scientific conclusions. For an explicit low-download fallback, use `CONFIG=configs/rk4_only.yaml` and a **new** DATA_ROOT; all other design specifications stay fixed.

The benchmark compares RK4 and dispersion with identical full-size synthetic source inputs. `budget.py` records the time ratio; `submit_train.sh` uses dispersion only if measured overhead is <=15%, otherwise RK4. The benchmark excludes I/O/validation/queues; no runtime guarantee. `submit_data.sh` checks the ideal transport wall time implied by the real preflight and worker count (10-day threshold); it refuses an over-budget projection unless explicitly overridden. Benchmark multiple dates and allow for retries, shared bandwidth and scheduler delays before committing. If the enhanced download is too costly, choose the fallback config before the full arrays. No extra 3-D/dispersion training run is mandatory; compare with constant control and add matched 3-D/RK4 ablations only if time permits. All three source ablations with enhanced transport use GFS-derived edge information; they are not strict observation-only controls.

### GUI contract and deployment

After training, `export_bundle.py` freezes the best checkpoint's exact architecture, station order, leads, geometry, acquisition configuration and feature schema. It exports CPU-compatible weights and a standalone `inference.py` API. The bundle is deliberately independent of the training repository and does not need labels, optimizer state, ARC, or the full historical dataset. Input is a normalized as-of atmospheric snapshot on frozen geometry; output is raw HRRR, correction, corrected temperature, validity mask, and optional attention/gate arrays. No GUI or real-time download adapter is implemented yet. Fetching the current continental inputs will be the substantive remaining deployment task; connecting a GUI to the prediction API should be straightforward. Arbitrary untrained locations and lead hours are not supported without a new query/geometry pipeline.

```bash
"$PYTHON" export_bundle.py --data "$DATA_ROOT/prepared" --run "$DATA_ROOT/runs/full" --output "$DATA_ROOT/full_gui_bundle"
tar -czf "$DATA_ROOT/full_gui_bundle.tar.gz" -C "$DATA_ROOT" full_gui_bundle
```

Copy the bundle, one or more example prepared `.npz` snapshots, and the repository to persistent/local storage before cleanup. In a local Python environment with NumPy/PyTorch:

```python
from inference import Predictor
p = Predictor("/path/to/full_gui_bundle", device="cpu")
r = p.predict_file("/path/to/snapshot.npz", station_ids=[p.targets[0]], lead_hours=[6, 12, 24, 48])
print(r["corrected_c"])
```

This interface is tested using synthetic data. The GUI must display the initialization and decision timestamps supplied by the retrieval layer, not assume a historical snapshot represents current weather.

### Other low-overhead improvements

- A small target-conditioned reliability gate uses per-modality valid-node fractions and query embeddings to scale the three attention contexts before fusion. Initialized at neutral multiplier 1 for present modalities; missing modalities are exactly zero. Gates are not probabilities or causal attribution.
- Full evaluation now retains compact signed predictions, raw HRRR, verification and local initial temperature for each valid case. `analyze_cases.py` uses them on CPU to report seasonal skill, HRRR large warming/cooling, observed hot/freezing conditions, fraction improved, and empirical coverage of lead-specific 90% residual intervals fitted on validation only. Those intervals are marginal empirical estimates, not guaranteed conditional coverage or formal conformal guarantees. Hot/freezing groups are retrospective diagnostics; no observed future temperature enters the model.
- Existing radius interventions, attention summaries, spatial holdout, matched baselines and paired block bootstrap remain. Diagnostics include modality gates and use the relevant transport origins. No added compulsory training seeds or model sweeps.

```bash
"$PYTHON" analyze_cases.py --run "$DATA_ROOT/runs/full" --output "$DATA_ROOT/report/full_cases"
# Only after freezing protocol and performing held-out test evaluation:
"$PYTHON" analyze_cases.py --run "$DATA_ROOT/runs/full" --output "$DATA_ROOT/report/full_cases" --allow-test
```

## 1. Frozen starting design

| Quantity | Default |
|---|---|
| HRRR prediction sites | 500 US CONUS GHCNh stations (eligibility and HRRR coverage checked) |
| Auxiliary observation nodes | 5,000 including targets |
| Candidate inventory | 7,500 metadata-selected stations, coverage-gated |
| Dates | 2021–2025 inclusive; 7,304 nominal initializations |
| Cycles | 00/06/12/18 UTC |
| Lead hours from HRRR initialization | 6, 12, 24, 48 |
| Nominal labels | 14,608,000; fewer after masks and embargoes |
| Transport | Isobaric + 3-D RK4 with optional dispersion; 850/700/500 hPa terminal levels |
| GFS context | 100×100 coarse points, 26 fields including pressure-level winds, temperature, height and RH |
| GOES | East + West, 4 km projected grid, 1,500×2,000, ABI infrared channels 8/10/13 |
| Satellite patch | 32×32 pixels, approximately 128×128 km on the projected plane; 2,961 patches |
| Neural model | Shared heterogeneous bipartite graph cross-attention; 64 latent dimensions, 4 heads per modality |
| GPU training | 50 sampled target sites × 4 leads per cycle; source encoders reused |
| Evaluation | All eligible target sites and leads, full validation/test on request |
| Splits | 2021–23 train, 2024 validation, 2025 test; label-valid-time embargo |
| Working storage reservation | Reserve at least 250 GB free home initially; 1–2 TB scratch for temporary downloads |

All are proposed counts, not evidence of available data. The configuration refuses to silently reduce target counts or relax coverage. The source station pool may need revision after the inventory audit. Targets and auxiliary sites are chosen from training-period coverage only. The model is one shared network, not 500 separate predictors.

## 2. Begin on ARC only after current HRRR work finishes

Upload this ZIP to an independent project directory. From an ARC shell:

```bash
unzip continental_mos_arc_v4_home.zip
cd continental_mos_arc
arc.quota
arc.limits
sinfo -p gpu-a100,gpu-h100,gpu-l40,cpu2022,cpu2023,cpu2025
```

See [home/scratch setup](docs/ARC_STORAGE.md) for the recommended code/venv/cache locations. Use a supported Python 3.11/3.12 module or environment (check `module avail python`); do not overwrite the existing HRRR environment. To create a separate venv:

```bash
mkdir -p logs
# Choose a supported Python 3.11/3.12 before submitting.
export BASE_PYTHON="$(command -v python3)"
sbatch slurm/setup.sbatch
```

The installer uses PyTorch's default wheel source, or the CUDA wheel index explicitly set in `TORCH_INDEX_URL`. Confirm wheel compatibility with ARC's installed driver before installing. Alternatively set `PYTHON` to a **separate** already compatible interpreter with all requirements installed. The package imports Herbie, ecCodes, netCDF4, boto3 and pyarrow. `environment-lock.txt` is generated by setup. GPU tests must run on a GPU compute node, not the login node.

Set the project-specific persistent and temporary paths:

```bash
export DATA_ROOT="$HOME/cmos_v4_data"
export RAW_ROOT="/scratch/$USER/cmos_v4_raw"
export PYTHON="$PWD/.venv/bin/python"
export CONFIG=configs/full.yaml
mkdir -p logs
bash start.sh
```

Wait for successful `cmos-setup` completion before running `start.sh`. `start.sh` submits only two jobs:
- `cmos-probe`: metadata inventory and two real station files, one HRRR cycle at all four leads, one GFS context cycle, 17 previous-cycle GFS wind/pressure forecast hours (including omega for enhanced mode) for the trajectory probe, and a full 4-km GOES mosaic. Produces `preflight.json` if successful.
- `cmos-bench`: full **source dimensions** (5,000 stations, 10,000 GFS nodes, full continental satellite mosaic) with 50 target queries across four leads, synthetic tensors on one A100. Produces `benchmark.json` with training step time and peak allocated memory. No forecast skill claim.

Monitor:

```bash
squeue -u "$USER"
sacct -j JOBID --format=JobID,State,Elapsed,ExitCode
cat "$DATA_ROOT/preflight.json"
cat "$DATA_ROOT/benchmark.json"
```

**Do not submit the full arrays if either probe fails.** The live NOAA adapters were not exercised in the authoring environment; the preflight is the first real check. If ARC compute nodes cannot access external archives, use a permitted transfer host/workflow rather than bypassing policy. Inspect logs for archive schema changes, GRIB descriptors, station availability and dependency errors.

## 3. Submit full acquisition and validation

After preflight succeeds, run:

```bash
bash submit_data.sh
```

Before submitting, run `arc.quota` and export `CONFIRMED_HOME_FREE_GB` to the actual free home GB. The conservative initial gate requires at least 250 GB.

This submits independent arrays for GHCNh, GFS and GOES, plus HRRR and RK4 transport arrays after station selection. A final preparation job depends on successful array completion. The script saves job IDs to `$DATA_ROOT/submitted_data_jobs.txt`. Array workers continue on individual source failures and record errors. The final coverage gate is authoritative.

Default 128 shards, concurrent tasks per source: station 12, GOES 8, GFS 8, HRRR 8, transport 8. These are **not** your ARC entitlement; check job submission limits and archive throughput. Override before launching, e.g. `SHARDS=64 STATION_PAR=8 GOES_PAR=4 GFS_PAR=4 HRRR_PAR=4 TRANSPORT_PAR=4 bash submit_data.sh`. Avoid unnecessary high request concurrency. Some failed downloads (404s etc.) reflect archive gaps and will not be repaired by retries.

```bash
"$PYTHON" pipeline.py --config "$CONFIG" --root "$DATA_ROOT" status
cat "$DATA_ROOT/audit.json"
```

Each successfully produced source shard is reused on restart. For a failed array, use the same shard count and resubmit only the necessary worker indices, e.g.:

```bash
sbatch --array=2,7,15%3 slurm/worker.sbatch goes 128
```

If preparation ran too soon or data have been repaired, run `sbatch slurm/stage.sbatch prepare` once prerequisites finish. `RESUBMIT_DATA=1 bash submit_data.sh` resubmits the dependency graph only after old jobs have stopped; completed records are skipped. `config_lock.json` prevents incompatible configurations sharing a data root. `station_ready.json` freezes the station ordering. `prepared/manifest.json` freezes the validated experiment. To alter the station selection or feature definitions, use a new data root; never edit an active manifest in place. Retrying a partial station-year file requires removing that station's paired cache record and JSON before selection is frozen. Do not delete source caches while workers are active.

The gate enforces at least 95% of eligible initialization snapshots in each time partition and 70% of nominal labels; individual source/label/GOES/transport gates are also configurable. Check actual missingness by variable, station and season before making scientific claims. A failed gate is not permission to automatically weaken it.

## 4. Training (after validated manifest)

Once both preflight and GPU benchmark pass and `prepared/manifest.json` exists, run:

```bash
EPOCHS=12 SEGMENTS=4 TARGET_SAMPLE=50 bash submit_train.sh
```

This submits CPU linear MOS (pooled ridge regression, penalty 0.001) and local MLP; GPU station-source attention, station+GFS attention, full heterogeneous benchmark-selected transport attention, and the full constant-velocity control (seed 42). Note that the first two source ablations still receive GFS-derived transport edge features; for an observation-only control, use `--modalities station --transport-mode constant` in a separate run. Each GPU experiment has a bounded chain of up to four 24-hour jobs, ending after training completes. The 21-hour soft limit leaves room for checkpointing. If a segment fails the next dependency may not run; inspect and resubmit that experiment explicitly. `complete.json` identifies runs that finished the requested epoch count. A run may have `best.pt` but be incomplete.

The checkpoint includes model, optimizer, RNG, deterministic epoch order, next snapshot position, partial metrics, and configuration/manifest identity. The script checkpoints every 100 batches and on time/signal boundaries; a hard kill can lose work since the latest checkpoint. Validation at an epoch boundary can restart from that epoch's completed training checkpoint. To make model selection affordable, per-epoch validation uses a fixed random 25% of validation cycles (all targets); full validation is available separately. Evaluation of the frozen best checkpoint uses all eligible cycles and targets. Never use the test results to tune parameters.

To continue one run, preserve its exact flags. Retrieve the chosen primary mode first (re-export when opening a new shell):

```bash
export PRIMARY_MODE=$("$PYTHON" -c 'import json,sys;print(json.load(open(sys.argv[1]))["primary_mode"])' "$DATA_ROOT/benchmark.json")
```

```bash
sbatch slurm/train.sbatch full --epochs 12 --target-sample 50 --seed 42 --transport-mode "$PRIMARY_MODE"
```

A medium configuration is an experiment, not the default: `--embedding 128 --heads 8` (new run name). Increasing model capacity or target sample increases cost. The implemented base architecture is direct graph cross-attention; source-to-source message passing and active acquisition are deferred.

### Budget check

Train snapshots before the embargo: 4,380. Approximate GPU training hours for E epochs = 4,380 × E × measured seconds/snapshot / 3,600. Add validation, I/O, queue delays and repeats. Full 500-target validation is more expensive than 50-target training; the GPU probe excludes that cost. Benchmark the actual prepared dataset too:

```bash
sbatch slurm/train.sbatch throughput_real --benchmark-steps 30 --target-sample 50 --transport-mode "$PRIMARY_MODE"
```

Use the measured numbers to choose `EPOCHS`/`SEGMENTS`. The initial chain caps scheduled training segments, not total month wall time. If projected costs exceed the 30-day budget, retain the five-year, full-spatial dataset, reduce model variants/epochs or target samples, and prioritize the complete baseline/full-model comparison. Do not promise an exact completion date on a shared scheduler.

## 5. Evaluation, ablations and analysis

Once training is complete, run full validation before freezing the test plan:

```bash
sbatch slurm/evaluate.sbatch full --target-sample 50 --seed 42 --transport-mode "$PRIMARY_MODE" --evaluate validation
sbatch slurm/evaluate.sbatch full_constant --target-sample 50 --seed 42 --transport-mode constant --evaluate validation
sbatch slurm/baseline.sbatch linear --model linear --target-sample 500 --evaluate validation
sbatch slurm/baseline.sbatch mlp --model mlp --target-sample 500 --evaluate validation
```

For final tests (only after architecture, comparison models and protocol are frozen), use the identical run flags and replace `--evaluate validation` with `--evaluate test --allow-test`. Raw HRRR has no trained model:

```bash
sbatch slurm/baseline.sbatch raw --model raw --evaluate test --allow-test
sbatch slurm/evaluate.sbatch full --target-sample 50 --seed 42 --transport-mode "$PRIMARY_MODE" --evaluate test --allow-test
sbatch slurm/evaluate.sbatch full_constant --target-sample 50 --seed 42 --transport-mode constant --evaluate test --allow-test
```

The station/GFS runs require the same `--modalities` flags used for training. Evaluation progress is saved periodically and can be resumed. For scientific final results, repeat full and key ablations with seeds 43 and 44 (new names). Optional experiments:

```bash
sbatch slurm/train.sbatch full_distance --transport-mode distance --target-sample 50 --epochs 12
sbatch slurm/train.sbatch full_prior --transport-mode rk4 --transport-prior-strength 1 --target-sample 50 --epochs 12
sbatch slurm/train.sbatch stations_constant --modalities station --transport-mode constant --target-sample 50 --epochs 12
sbatch slurm/train.sbatch uniform --uniform --target-sample 50 --epochs 12
sbatch slurm/train.sbatch station_goes --modalities station,goes --target-sample 50 --epochs 12
sbatch slurm/train.sbatch radius1000 --radius 1000 --target-sample 50 --epochs 12
sbatch slurm/train.sbatch west_holdout --holdout-fraction 0.2 --target-sample 50 --epochs 12
sbatch slurm/diagnostics.sbatch full --cycles 24 --targets 12 --radii 250 500 1000 2000 3000
```

For holdout, westernmost 20% of targets receive no training loss; they can still provide observed features as auxiliary nodes. This is target-label generalization, not a strict unseen-sensor experiment. Use a separate comparison group with matching support. A sparse GP baseline is not implemented in this version. Attention radius interventions remove distant source nodes at inference; radius-retrained models are a distinct experiment. Attention is predictive association, not a physical causal effect.

Aggregate results after the matching runs are evaluated:

```bash
"$PYTHON" report.py --runs "$DATA_ROOT/runs" --output "$DATA_ROOT/report" --split test
```

`report.py` outputs CSV and LaTeX tables with RMSE, MAE, bias and paired seven-day calendar-block bootstrap intervals versus raw HRRR. Evaluate sensitivity to block lengths in the eventual paper. It checks support and skips mismatched target/label sets. `diagnostics.py` produces per-head mean distance, 90% mass radius, entropy, example attention arrays and inference radius comparisons. `docs/methodology.tex` is an Overleaf-compatible research report template. It contains no invented results.

## 6. Data, time and units contract

- HRRR initialization `t`; target error `observed(t+h) − HRRR(t,h)` in °C. HRRR extended forecasts requested at 00/06/12/18 UTC using selective AWS GRIB messages via Herbie. Target baseline temperature required. Other fields include dewpoint, surface pressure, mean sea-level pressure and total cloud cover when available. HRRR grid-nearest sampling, 15-km maximum distance; no unrotated grid-relative HRRR winds.
- **Retrospective study, not proof of operational availability.** The decision time is assumed `t+3h`. All station features use observations no later than `t−1h`, within 90 min prior tolerance. GFS context is the previous cycle at F06 valid at t; transport uses that same cycle at F06, F09, ..., F54, never future analysis. GOES file scan-end and creation timestamp must be at or before t, with a maximum 90-min scan age. HRRR publication timestamps and actual station ingestion timestamps are not recovered from archives. Manifest availability timestamps are explicitly marked assumed, not observed. Lead h is measured from initialization, not decision; 6h gives nominal 3h remaining from decision. If operational claims are required, obtain archive dissemination logs or run conservative latency sensitivity tests.
- GHCNh rather than ISD (ISD ceased updates August 2025). Station-year Parquet with PSV fallback on retrieval/schema failure. Metadata from station catalogue; values screened with conservative QC allowlist 0,1,4,5 and physical ranges, missing blank QC by default. GHCNh QC is source dependent; audit its documentation and observed code frequencies before publication. Duplicate times use first nonmissing value per field. Verification is nearest valid temperature within ±35 min, inclusive of possible future verification relative to nominal valid time; no verification enters inputs. Chronological embargo includes max lead and 35-min label tolerance. The train-only station eligibility gate does not use validation/test temperatures for selection. Static station metadata may itself be retrospective; station moves need separate audit.
- GFS grid is sampled from 0.25° previous-cycle forecast, using 100×100 nodes on a broad lat/lon domain. Missing below-ground upper-air fields remain NaN. Pressure variables use Pa, temperatures K before physical scaling. Winds eastward/northward m/s. Model scales inputs using fixed physical constants, not statistics computed from validation/test. Raw winds are retained in m/s for edge features. Geographic elevation in meters, lat/lon degrees.
- GOES C08/C10/C13 full-disk scenes, nearest-neighbour reprojection onto a Lambert azimuthal equal-area 4-km grid; two satellites mosaicked by a view-angle proxy and DQF=0. This is a 4-km projected spacing, not a guarantee of uniform effective resolution. Scan timestamps are checked. Unknown/invalid pixels are NaN (the model encodes masks); no artificially filled imagery. GOES-17/18 and 16/19 transition windows may cause coverage gaps. Satellite sensor calibration and cross-satellite discontinuities are potential confounders. One image per initialization, no duplication by station or lead.
- GOES fields stored normalized in float16 (~18 MB per snapshot), then cast to float32 and optionally BF16 in model computations. Other numeric arrays float32. Data organized by atmospheric cycle, not row per target. Graph edges constructed dynamically, no stored dense time-varying edge array.

## 7. Storage layout and architecture

```
$DATA_ROOT/
  config_lock.json, candidates.csv, sources.csv, targets.csv
  station_cache/    # station-wise aligned features and verification, with provenance
  station_x.npy, station_wind.npy, station_y.npy
  parts/{hrrr,gfs,goes,transport}/    # per-cycle parts with URL metadata
  failures/                # retry/error records
  prepared/
    geometry.npz
    manifest.json
    snapshots/YYYYMMDDTHHMMZ.npz
    goes/YYYYMMDDTHHMMZ.npz   # hardlink, not another mosaic copy
  runs/ diagnostics/ report/
```

Uncompressed GOES payload about 131.5 GB for five years; final numeric prepared data roughly 140–150 GB (actual coverage, fixed fields and masks matter). The v4 prepared dataset hard-links immutable GOES parts (no duplicate mosaic bytes); small tabular and transport source arrays remain alongside their prepared versions. Raw satellite/GRIB downloads are temporary; aggregate transfers can be multiple TB. A compact snapshot and one mosaic sidecar per initialization keep inode usage manageable; store persistent artifacts/checkpoints outside purgeable scratch in accordance with ARC rules. Do not commit datasets or checkpoints to Git.

```
GHCNh nodes -> station MLP --------------------\
GFS nodes   -> atmospheric MLP -----------------+-> separate multi-head cross-attention
GOES mosaic -> 32×32 tiles -> shared CNN -------/                  |
HRRR + target local features + location + h -> query MLP ----------+
                              |                                    |
                              +------ concatenate <--- fusion(3×64 -> 64)
                                              |
                                      regression MLP -> error
                                              |
                                       raw HRRR + error
```

The graph is heterogeneous and bipartite (direct target queries). Each modality has its own learned Q/K/V and edge bias, normalized across that modality's candidate source nodes. Edge features use great-circle distance, bearing, elevation difference, wind-aligned transport, lead time, and three upstream distances with three validity indicators and optional spread-dependent proximity channels. Source geometry is static, attention dynamic. Default score is scaled dot product plus learned edge bias; no fully connected source-to-source graph. CNN and all encoders trained jointly. Memory bounded by query and patch chunking with activation checkpointing; no GPU performance guarantee before benchmark.

## 8. Offline verification and known limitations

v1 locally executed: synthetic forward/backward, masked attention (including fully missing imagery), geodesic distances, chunk equivalence, lead ordering, deterministic train/resume and held-out synthetic evaluation, mock archive-to-prepared integration, linear ridge baseline, diagnostic export and report generation. Shell syntax checked. See `TEST_RESULTS.txt` for the v3 reruns. **Not tested here:** actual NOAA network retrieval, real archive field schemas, complete station inventory, live ARC execution, full-size GPU runtime, month-long throughput or real forecast skill. The package is launch-ready for preflight, not certified production-ready. If failures occur, send exact logs and the preflight JSON, rather than lowering gates or modifying the old HRRR project.

## Sources and reference documentation

- NOAA GHCNh: https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly
- GHCNh documentation and station catalogue: https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/doc/
- NOAA HRRR AWS: https://registry.opendata.aws/noaa-hrrr-pds/
- NOAA GFS AWS: https://registry.opendata.aws/noaa-gfs-bdp-pds/
- Herbie: https://herbie.readthedocs.io/en/stable/
- NOAA GOES: https://registry.opendata.aws/noaa-goes/
- UCalgary ARC guide: https://rcs.ucalgary.ca/ARC_Cluster_Guide
- ARC GPU requests: https://rcs.ucalgary.ca/How_to_request_GPUs_for_batch_jobs_on_ARC

The diagnostics CSV also includes attention-weighted distance to each valid backward origin (`upstream_distance_850_km`, `upstream_distance_700_km`, `upstream_distance_500_km`); missing trajectories produce blank values. These summarize proximity to the transport prior, not causal influence. The same diagnostic can be computed for the constant and distance controls because the prepared data retain origins independently of model choice.

GFS archive product reference: https://www.nco.ncep.noaa.gov/pmb/products/gfs/nomads/ ; Herbie GFS template: https://github.com/blaylockbk/Herbie/blob/main/src/herbie/models/gfs.py . Historical availability of the preferred 1-degree product is not guaranteed; use the documented same-run fallback and actual preflight logs.

GFS VVEL units and fields: https://www.nco.ncep.noaa.gov/pmb/products/gfs/gfs.t00z.pgrb2.0p25.f000.shtml ; HYSPLIT context (not equivalent to our solver): https://www.arl.noaa.gov/hysplit/ .
