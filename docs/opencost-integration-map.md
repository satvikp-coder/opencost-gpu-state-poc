# OpenCost Integration Map (`#4260` / LFX 2027 Term 1)

This document maps how the zero-dependency 4-state GPU busy/idle classifier (`opencost-gpu-state-poc` v0.8) plugs into `opencost/opencost` (`develop` @ `3535a89e`) with a **default-OFF feature flag** so existing OpenCost behavior remains byte-identical when disabled.

## 1. Exact `opencost/` Insertion Points (Verified Read-Only)

| Layer | File & Line | Existing Symbol / Behavior | Integration Role (Feature-Flagged) |
| :--- | :--- | :--- | :--- |
| Metric names | `modules/collector-source/pkg/metric/metrics.go:64-65` | `DCGMFIPROFGRENGINEACTIVE` (`DCGM_FI_PROF_GR_ENGINE_ACTIVE`), `DCGMFIDEVDECUTIL` (`DCGM_FI_DEV_DEC_UTIL`) | Add optional v4.9+ aliases (`GR_ENGINE_UTIL_RATIO`, `TENSOR_UTIL_RATIO`, `DRAM_UTIL_RATIO`, `FB_USED_BYTES`/`FB_FREE_BYTES`, `DEC_UTIL_RATIO`) behind resolver. |
| Prometheus queries | `modules/prometheus-source/pkg/prom/metricsquerier.go:1184,1202,1256,1274,1293,1311,1329` | `queryFmtGPUsUsageAvg`, `queryFmtGPUsUsageMax`, `queryFmtDCGMDeviceInfo`, `queryFmtDCGMDeviceUptime`, `queryFmtDCGMContainerUsageAvg`, `queryFmtDCGMContainerUsageMax`, `queryFmtGetGPUInfo` | Query optional profiling/VRAM signals alongside `GR_ENGINE_ACTIVE` only when the state-classifier flag is enabled. |
| Collector scrape comments | `modules/collector-source/pkg/collector/collector.go:1413,1438,1522` | `DCGM_FI_PROF_GR_ENGINE_ACTIVE` & `DCGM_FI_DEV_DEC_UTIL` collection | Mirror the same resolver names and preserve missing metrics as absent (never `0`). |
| Cost model GPU apply | `pkg/costmodel/allocation_helpers.go:837-930` | `applyGPUInfo`, `applyGPUsAllocated` (`GPUHours = res.Data[0].Value * hrs`; note line 872 `GR_ENGINE_ACTIVE` is 0-1) | Attach optional `GPUStateBreakdown` alongside existing `GPUAllocation` without mutating `GPUHours` or `GPUCost`. |
| Core Allocation struct | `core/pkg/opencost/allocation.go:67-70,106,114-134` | `GPUHours`, `GPUCost`, `GPUCostAdjustment`, `GPUCostIdle`, `GPUAllocation` (`@bingen:field[version=23]`), `GPUAllocation.SanitizeNaN()` | Add optional pointer field (new `@bingen:field` version or separate annotation/metrics side-channel) so existing bingen/JSON consumers stay compatible. |

## 2. Feature-Flagged Rollout Plan (Default OFF)

1. **Flag OFF (default):** Do not run extra PromQL queries, do not allocate breakdown structs, emit zero new metrics. Byte-identical output to upstream `develop`.
2. **Shadow / observe mode:** Emit bounded low-cardinality Prometheus gauges/counters (`opencost_gpu_state_hours` with `cluster`, `namespace`, `pod`, `container`, `gpu_uuid`, `state`) and compare `unknown` rate against `#4498` `gpuUsageAvailable`.
3. **Allocation annotation mode:** Populate optional state-hour fields on `Allocation` (`ActiveHours`, `StandbyHours`, `IdleHours`, `UnknownHours`) satisfying `Active + Standby + Idle + Unknown == GPUHours` (within `1e-9`).
4. **Savings / recommendations (out of scope for phase 1):** Only after threshold calibration on real production traces and explicit maintainer approval.

## 3. Source Parity & `#4615` / `#4498` / `#4532` Rules

- **Missing / non-finite metrics (`#4498`, `#4532`):** `nil`, `NaN`, `+Inf`, `-Inf` always map to `unknown`, never `idle`.
- **Collector vs Prometheus parity (`#4615`):** `opencost#4615` (open PR) proposes `pod_resources_reserved` so scheduled pods are counted from scheduling time. Note `pod_resources_reserved` is **not** yet present in `origin/develop` (`3535a89e`). Any waiting pod with `GPUHours > 0` and zero DCGM series **must** stay `unknown`, never `idle`.
- **Separation from fractional/MIG pricing (`#3828` / `HAMi#3073`):** `#4260` classifies *what a GPU is doing* (per-GPU state hours), keeping `GPUHours` conserved. Fractional/shared MIG price division belongs to the pricing/dedup layer (e.g., `Project-HAMi/HAMi#4150` merged dedup + `#3073` reconciliation).
- **Bounded label cardinality:** Export state hours using only `cluster`, `namespace`, `pod`, `container`, `state` (optional `gpu_uuid` bounded per node). Never attach raw error strings, thresholds, or high-churn request IDs as Prometheus labels.
