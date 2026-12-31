# PromQL Validation Queries (OpenCost `#4260` / `#4498` / `#4615`)

All metric names match `metrics.go` (`dcgm-exporter` `<= 4.8.4` vs `>= 4.9.0` per `#4282`) and OpenCost's `modules/prometheus-source/pkg/prom/metricsquerier.go` / `modules/collector-source/pkg/metric/metrics.go`.

## 1. Graphics Engine Activity (Legacy vs `4.9.0+`)
```promql
# Legacy (<= 4.8.4, currently queried by OpenCost)
DCGM_FI_PROF_GR_ENGINE_ACTIVE

# dcgm-exporter >= 4.9.0 (#4282 rename)
DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO

# Unified fallback
DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO or DCGM_FI_PROF_GR_ENGINE_ACTIVE
```

## 2. Optional Compute / Memory-Bound Disambiguators
```promql
# Tensor pipe utilization (0-1)
DCGM_FI_PROF_TENSOR_UTIL_RATIO or DCGM_FI_PROF_PIPE_TENSOR_ACTIVE

# DRAM active ratio (0-1)
DCGM_FI_PROF_DRAM_UTIL_RATIO or DCGM_FI_PROF_DRAM_ACTIVE

# VRAM used ratio (keep bytes pair and MiB pair separate — never mix units)
DCGM_FI_DEV_FB_USED_BYTES / (DCGM_FI_DEV_FB_USED_BYTES + DCGM_FI_DEV_FB_FREE_BYTES)
DCGM_FI_DEV_FB_USED / (DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE)
```

## 3. NVDEC Video Decode (Separate Axis from LLM Decode)
```promql
# Legacy percent (0-100) vs >= 4.9.0 ratio (0-1)
DCGM_FI_DEV_DEC_UTIL / 100
DCGM_FI_DEV_DEC_UTIL_RATIO
```

## 4. Missing-vs-Zero Coverage Check (`#4498`)
```promql
# Count observed scrapes per GPU over 5m against expected scrape cadence
count_over_time((DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO or DCGM_FI_PROF_GR_ENGINE_ACTIVE)[5m:15s])
```

## 5. Pre-Container Reserved Pods (`#4615` — Collector-Source Only!)
> **Caveat:** `pod_resources_reserved` is introduced by open PR `opencost/opencost#4615` on **`collector-source` only** (emitted for every scheduled pod that is not `Succeeded` or `Failed`). `prometheus-source` still uses `kube_pod_container_status_running`. Waiting pods with `GPUHours > 0` and no DCGM samples must remain **`unknown`** (per `#4498`), not `idle`.
```promql
# Collector-source internal metric (not emitted by standard kube-state-metrics)
pod_resources_reserved
```
