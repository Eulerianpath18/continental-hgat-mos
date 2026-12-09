# Data pipeline and reproducibility

## Inputs and provenance

- NOAA HRRR surface forecasts (temperature, dew point, surface pressure, MSLP and total cloud cover) at target locations; forecasts initialized four times daily, 6/12/24/48 h leads.
- NOAA GFS previous-cycle F06 context, valid at the HRRR initialization; six surface and five predictors at 850/700/500/250 hPa (26 total). Separate GFS forecast winds provide trajectory features.
- GOES ABI infrared bands 8/10/13, East/West mosaics in a nominal 4 km equal-area projection.
- Surface observations from a mixed network, including NOAA GHCNh, Iowa Environmental Mesonet, Environment and Climate Change Canada and USDA SNOTEL/SCAN. The available archived station acquisition code is primarily GHCNh; the live multi-network selection/recovery utilities and exact selected IDs are not in this release. Some recovered Canadian auxiliary records have provisional QC. Do not present the archived selection as the production network.

Acquisition modules: `stations.py`, `sources.py`, `transport.py`, `pipeline.py`. The original `configs/full.yaml` is a design configuration, not a production data manifest. Full-scale download/assembly requires the original station selection and quality/provenance audit. NOAA files and third-party station data remain subject to their respective terms. Do not redistribute these without checking permissions.

## As-of contract

Station observations are aligned to initialization minus one hour (90-minute matching age). HRRR verification uses nearest temperature within 35 minutes. The assumed issuance time is initialization +3 hours; e.g., a six-hour initialization lead is nominally three hours after issuance. Publication timestamps are not independently verified. Forecast products are retrospective, not guaranteed operationally available. The partition embargo rejects cycles whose latest verification overlaps the next partition.

For v5.1, a previous forecast residual for initialization s and historical lead ℓ is nominally available at max(decision(s), s+ℓ+95 min), comprising 35 min verification tolerance and assumed 60 min reporting delay. Only residuals whose availability is at or before current initialization enter features. For each of four historical leads, retain latest residual (≤72 h old), age, 24 h and 72 h means: 16 features at targets only. Missing values are NaN and separately masked. Run `python build_residual_v51.py --source /path/to/v4/prepared --output /path/to/new/prepared` to construct a new train/validation-only dataset. The builder does not read test snapshots; GOES sidecars are hardlinked when possible. Never overwrite the frozen v4 dataset.

v5.3 uses exact 6/12/24 h lagged train/validation predictors, requiring prior nominal decision and availability ≤ current initialization. Missing cycles are masked; there is no nearest/future substitution. Validation history may include eligible earlier training inputs. Past labels are not loaded as temporal features. Test loading is blocked in v5.3; keep test evaluation separate and frozen.

## Prepared data contract

A dataset root contains `manifest.json`, `geometry.npz`, and per-cycle `.npz` snapshots plus optional GOES sidecars. See `data.py` or `v53_temporal/data.py` for actual validation and `make_demo_data.py` for a small schema example. Manifest records lead hours, model config, partition boundaries, snapshot paths, UTC initialization/decision/maximum input availability. Geometry arrays named station/gfs/goes/target contain latitude, longitude, elevation. Snapshot arrays include station, gfs, goes (or sidecar), target, hrrr, observed; optional source and label masks, winds, transport origins, 3-D origins, pressure, spread and survival. The loader checks required dimensions; source publication claims must be audited separately.

The chronological split was 4,351 train cycles (8,637,735 labels), 1,454 validation (2,852,151 labels), and 1,429 locked test (2,761,694 labels). The v5.1 development data contain 5,805 train/validation cycles. No production data or fitted parameters are distributed. The offline demos intentionally use a much smaller feature schema and cannot reproduce scientific scores.

## Reproduction checklist

1. Recover and audit the exact frozen station IDs, network selection, QC policies, original acquisition manifests and runtime environment.
2. Recreate prepared snapshots and verify label counts, temporal partitions, timestamps and checksums. Keep the test year inaccessible during development.
3. Construct historical residual data separately; verify temporal eligibility. Benchmark the intended GPU and measure allocated and reserved CUDA memory plus host RAM.
4. Train fixed seeds with identical data and controls; retain run configurations, histories and checkpoints. Add paired blocked uncertainty estimates and equal-compute comparisons.
5. Freeze the protocol before a single independent test evaluation. Report the validation and test partitions distinctly.

The exact production data and some live ARC adaptations are absent from the current source bundle. This is a runnable research-code release, not an independently reproduced benchmark.
