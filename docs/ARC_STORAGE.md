# ARC storage layout (v4)

The existing HRRR experiment is independent. Never delete the home directory or unrelated files. The old experiment has been backed up separately. Check `arc.quota` and `arc.limits` before proceeding. ARC scratch is purgeable and is not persistent storage.

Use two roots:

```bash
export DATA_ROOT="$HOME/cmos_v4_data"
export RAW_ROOT="/scratch/$USER/cmos_v4_raw"
export CONFIG=configs/full.yaml
export PYTHON="$PWD/.venv/bin/python"
```

The repository, environment, logs, processed source shards, prepared dataset, checkpoints, reports, and GUI exports reside in home. Only raw GRIB/GOES transfers and disposable per-job files reside in scratch. Station files are fetched and parsed in memory. The Slurm worker and preflight scripts create private scratch directories, point TMPDIR and HERBIE_CACHE there, and remove only their own temporary directory on normal exit. Interrupted jobs may leave orphan raw directories; inspect before manually removing those. No old HRRR data is removed by this project.

Each processed source shard is written atomically directly to home, followed by SHA-256 provenance. Resumed workers verify completed shards. Preparation verifies those checksums and assembles compact snapshots. GOES mosaics are float16 and hard-linked into the prepared dataset rather than copied. Both names refer to the same inode; do not modify either. Smaller station/GFS/HRRR/transport arrays are copied into training snapshots; the original source parts remain for audit and retry. No destructive cleanup of the accepted data is automatic. A prepared dataset archive must include both `prepared/snapshots/` and `prepared/goes/`; ordinary tar will archive both when invoked on prepared. Standalone inference NPZ files containing all arrays still work; `Predictor.predict_file` also supports the new sidecar layout.

The initial submission requires an operator-confirmed available home quota of at least 250 GB. The expected retained numerical footprint is about 160–190 GB before environment, logs, checkpoints, and outputs; reserve 250 GB or more for uncertainty. This is an engineering budget, not a hard quota guarantee. Monitor `arc.quota` during acquisition and after preparation. Do not start duplicate arrays. If resuming with less than 250 GB free, reassess remaining required storage rather than treating the gate as a measured quota check.

Start with a new root and the original full continental configuration. If the real archive probe or GPU benchmark fails, inspect the logs; do not start acquisition. The reduced-download `configs/rk4_only.yaml` is an explicit fallback requiring a fresh data root and matching probes. The one-month budget is conditional on actual source throughput, GPU availability and verified coverage. Export checkpoints and GUI bundles to a local computer before ARC access ends.
