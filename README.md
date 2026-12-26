# OpenCost #4260 — Standalone 4-State GPU Classifier PoC

Zero-dependency Go prototype illustrating the 4-state GPU busy/idle classification design for [opencost#4260](https://github.com/opencost/opencost/issues/4260) (LFX Mentorship 2027 Term 1).

## Design Links
- **`opencost#4498`**: Treats `nil` / missing metrics as `unknown` (never `idle`).
- **`opencost#4282`**: Prefers `dcgm-exporter` 4.9.0+ `DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO` with fallback to legacy `DCGM_FI_PROF_GR_ENGINE_ACTIVE` (also verified `DCGM_FI_DEV_DEC_UTIL_RATIO` / `DCGM_FI_DEV_GPU_UTIL_RATIO`).
- **`opencost#4532`**: Treats `NaN`, `+Inf`, and `-Inf` as unavailable (matching `GPUAllocation.SanitizeNaN()`).

## Important Caveats
- Default thresholds in `DefaultThresholds()` are **uncalibrated hypotheses** to tune against real LLM inference and training workloads during LFX benchmarking.
- `testdata/synthetic_llm_trace.csv`, `testdata/synthetic_dcgm_scrape.prom`, and all unit test inputs are **synthetic fixture values**, not real GPU benchmarks.
- Metric provenance: `DCGM_FI_PROF_GR_ENGINE_ACTIVE` / `DCGM_FI_DEV_DEC_UTIL` come from OpenCost; `DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO` / `DCGM_FI_DEV_DEC_UTIL_RATIO` come from `opencost#4282`; `DCGM_FI_PROF_PIPE_TENSOR_UTIL_RATIO` / `DCGM_FI_PROF_DRAM_UTIL_RATIO` reflect `opencost#4260` 4.10.0 notes and should be confirmed against live `/metrics`.
- Anti-flap hysteresis (`-debounce N`, default `1`) emits `unknown` immediately and resets any pending transition streak so missing telemetry is never masked as a valid GPU state.
- AI coding tools were used to help scaffold tests and boilerplate; all code, metric names, and test runs were verified locally.

## Usage & Verification
```bash
go vet ./...
go test -v -count=1 ./...
go run ./cmd/replay -file testdata/synthetic_llm_trace.csv -debounce 2
go run ./cmd/replay -file testdata/synthetic_llm_trace.csv -debounce 2 -format json
go run ./cmd/replay -file testdata/synthetic_dcgm_scrape.prom
```

## Optional GPU Trace Collector (Colab T4 / Local)
```bash
# Run in a GPU session during an idle -> load -> idle pass (writes blank profiling columns if dcgmi is unavailable):
python3 scripts/collect_gpu_trace.py -o traces/run.csv -n 60 -i 1.0
go run ./cmd/replay -file traces/run.csv
```
