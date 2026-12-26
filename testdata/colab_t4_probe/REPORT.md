# OpenCost #4260 — Colab T4 Hardware Telemetry Probe Report

- **Captured (UTC):** 2026-12-26T14:41:59.383873+00:00
- **Dry run:** False
- **Python / OS:** 3.13.18 / Linux 6.6.159+
- **GPU query:** `name, driver_version, memory.total [MiB], compute_cap, clocks.max.sm [MHz], clocks.max.memory [MHz], power.limit [W]
Tesla T4, 580.82.07, 15360 MiB, 7.5, 1590 MHz, 5001 MHz, 70.00 W`
- **`dcgmi` installed:** False
- **`dcgmi` profiling status:** `not_installed`
- **`t4_trace.csv` rows:** 120

## Column Completeness (`t4_trace.csv`)

| Column | Non-null | Total | Coverage |
| :--- | ---: | ---: | ---: |
| `DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO` | 0 | 120 | 0.0% |
| `DCGM_FI_PROF_PIPE_TENSOR_UTIL_RATIO` | 0 | 120 | 0.0% |
| `DCGM_FI_PROF_DRAM_UTIL_RATIO` | 0 | 120 | 0.0% |
| `DCGM_FI_DEV_FB_USED` | 120 | 120 | 100.0% |
| `DCGM_FI_DEV_FB_FREE` | 120 | 120 | 100.0% |

## Per-Phase `nvidia-smi` Summary

| Phase | Samples | VRAM min/med/max (MiB) | Util min/med/max (%) | Power min/med/max (W) |
| :--- | ---: | :--- | :--- | :--- |
| `idle_before` | 20 | 3.0 / 3.0 / 3.0 | 0.0 / 0.0 / 0.0 | 10.4 / 10.8 / 12.4 |
| `kv_pinned_standby` | 24 | 6769.0 / 6769.0 / 6769.0 | 0.0 / 0.0 / 0.0 | 28.8 / 29.2 / 30.0 |
| `memory_bound_decode` | 28 | 6837.0 / 6837.0 / 6837.0 | 74.0 / 84.0 / 88.0 | 57.8 / 67.7 / 72.6 |
| `compute_bound_prefill` | 29 | 6965.0 / 6965.0 / 6965.0 | 87.0 / 99.0 / 99.0 | 47.2 / 65.9 / 67.3 |
| `idle_after` | 19 | 6899.0 / 6899.0 / 6899.0 | 0.0 / 0.0 / 0.0 | 32.6 / 33.3 / 37.3 |

## Why Blank Profiling Columns Are Preserved

In restricted GPU containers without DCGM profiling privileges (`CAP_SYS_ADMIN`), `dcgmi` profiling counters are unavailable. 
This probe intentionally leaves `DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO`, `DCGM_FI_PROF_PIPE_TENSOR_UTIL_RATIO`, and `DCGM_FI_PROF_DRAM_UTIL_RATIO` blank (``) instead of proxying them from `nvidia-smi` `utilization.gpu`, 
matching `opencost#4498` (missing data is `unknown`, never `idle`).
