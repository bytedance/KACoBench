# E1 — Prithvi WxC 2300M / MERRA-2 rollout

The pinned model runs in FP32 on eight MERRA-2 initializations. Each candidate
executes four autoregressive steps and returns forecasts at +6h and +24h.
Public self-check uses a separate initialization excluded from formal scoring.

The runtime mapping is frozen against Prithvi-WxC v1.0.0 and official validation
revision `79dabfcd17abe77e2d5c696707c0164a04f2ec01`. Channels retain the official
surface-first, then vertical-variable-major/level-minor order. Official
musigma input/static scalers and square-root anomaly-variance output scalers are
loaded from the frozen NetCDF assets. Four 6-hour rollout steps retain step 0
for +6h and step 3 for +24h; the trusted scorer computes per-variable
latitude-weighted RMSE divided by anomaly standard deviation. No raw NetCDF or
future target is mounted to the candidate.
