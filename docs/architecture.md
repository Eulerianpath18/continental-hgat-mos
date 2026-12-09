# Architecture and mathematical specification

The implementation uses heterogeneous **bipartite cross-attention**, not the original additive GAT operator. Each target/lead query aggregates from station, GFS and satellite nodes independently. There is no source-to-source graph message passing or repeated transformer stack.

## Encoders and shapes

With batch size B=1, 500 targets and 4 leads, the target tensor is [B,4,500,37] in v5.1+. Original v4 has 21 features: 12 local observations, 5 HRRR predictors and 4 cyclical time predictors. v5.1 adds 16 historical error features. Source tensors are [B,5000,12], [B,10000,26], and [B,3,1500,2000]. Missing inputs are zero-filled with separate finite-value masks; geography is represented by unit-sphere Cartesian coordinates plus elevation and elevation validity. The target encoder also receives normalized lead and raw HRRR temperature. Station/GFS/target MLPs project to 64-dimensional node embeddings via a 128-unit hidden layer, GELU and layer normalization. GOES patches of 32×32 pixels are processed by a shared 3-layer CNN with input validity channels, pooling, geography projection and layer normalization; the nominal patch count is 47×63 = 2,961. Patch validity requires at least 50% valid band-pixels. The model uses 4 heads of width 16 per modality.

## Physics-informed edges

For each target/lead, the preprocessing uses winds from the preceding GFS run (t−6 h), with forecasts valid at 3-hour intervals from t to t+48. For fixed-pressure origins, integrate backward at 850, 700, 500 hPa. For 3-D origins, integrate latitude, longitude and pressure with omega (Pa/s), interpolating at 1000, 925, 850, 700, 500, 300 hPa. In radians, dφ/ds = v/R, dλ/ds = u/(R cosφ), dp/ds = ω. The nominal RK4 step is 30 minutes. Terrain and domain violations invalidate paths.

Four stochastic members receive Gaussian horizontal increments with variance 2D|Δs| per coordinate following each drift step, D=20,000 m²/s. The retained RMS horizontal origin spread σ is heuristic; this is not a calibrated uncertainty ensemble or exact reverse-time conditional diffusion. The edge feature exp(−ρ²/[2 max(σ,50 km)²]) uses distance ρ from a deterministic upstream origin. At least two valid stochastic members are required. The model's 19-dimensional edge vector includes geographical distance, bearing, elevation difference/validity, along/cross-wind, constant-wind displacement residual, wind validity, lead, three trajectory-origin distances, their validity and three stochastic proximity features. Dispersion mode uses 3-D origins; the 2-D and 3-D distance channels are not simultaneously concatenated. Pressure and survival metadata are not directly neural inputs. An optional explicit transport prior is disabled by default.

A 19→16→4 edge MLP supplies additive head-specific attention biases. Bias-free Q/K/V projections are distinct by modality. Transport influences scores rather than imposing a physical law or transforming values directly.

## v5.2 multiscale attention

Station radii: 50, 500 km; GFS/GOES radii: 150, 750 km. These are experimental thresholds. The bands partition geographical distance, while attention within every band retains the full edge features. For each nonempty band s, softmax over valid nodes produces α(j|s). A linear gate on the 64-D projected target query and three log(1+valid node count) values produces 4×3 logits; masked softmax across bands yields β(s). Effective weights are β(s(j))α(j|s(j)). Empty bands get zero mass; all missing sources yield zero context. The gate starts at uniform mass over nonempty scales. Value projections are shared across bands and aggregation uses one matrix multiply. The model is dense, not sparse hierarchical routing.

## v5.3 temporal attention

Station and GFS historical slots are exact predecessors at 6, 12, 24 h. Each lag uses the same modality encoder as current inputs. Three learned lag embeddings modify past keys and values; the current node supplies the query. A masked softmax across history slots per node/head gives the temporal context, followed by a bias-free output projection and a vector sigmoid residual gate. The gate starts with bias −2 and zero weights. With no valid history, the update is exactly zero. Only currently valid source nodes participate in subsequent spatial attention. No historical GOES mosaic or lag-dependent trajectory is added. Temporal weights depend on the source node, not target or forecast lead.

## Decoder and training

Independent reliability gates use target embedding and per-modality coverage fractions (2×sigmoid; zero for absent modalities). Concatenate the three gated 64-D contexts, map 192→64, concatenate target embedding, and regress the temperature residual via 128→128→64→32→1 with GELU and dropout (0.1 on first two hidden layers). Corrected forecast is raw HRRR plus residual. Optimize masked MSE with AdamW, learning rate 3e−4, weight decay 1e−4, gradient clipping 1.0, seed 42, batch size one cycle. Best checkpoint minimizes pooled validation RMSE. BF16 mixed precision and chunking/checkpointing manage memory; potential source–query pairs exceed 35 million per cycle. Model sizes at production input dimensions: 148,841 (v4), 152,937 (v5.1), 155,385 (v5.2), 205,049 (v5.3). No independent test scores are supplied.

Attention distributions can be studied as learned nonlocal kernels; they are not direct evidence of causal meteorological influence. Perturbation and blocked evaluation would be needed to substantiate physical interpretation.

Implementation: [v4](../model.py), [v5.2](../v52_multiscale/model.py), [v5.3](../v53_temporal/model.py), [transport](../transport.py). The archived [methodology TeX](methodology.tex) describes an earlier single-scale version.
