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
go run ./cmd/replay -file testdata/colab_t4_probe/t4_trace.csv -debounce 2
```

## Real Colab T4 Counter-Availability Check
Verified artifacts from a real Google Colab **Tesla T4** run (`2026-12-26T14:41:59Z`, driver `580.82.07`, `15360 MiB`, compute capability `7.5`, Linux `6.6.159+`, Python `3.13.18`) are stored separately from synthetic fixtures in `testdata/colab_t4_probe/` (captured via `notebooks/opencost_t4_hardware_probe.ipynb`; UUID redacted to `GPU-sha256-9818d9d4da68`):
- **`dcgmi` availability**: `has_dcgmi: false` (`dcgmi_prof_status: "not_installed"`). `nvidia-smi` and `pynvml` were available.
- **`t4_trace.csv` completeness (120 rows)**: `DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO`, `DCGM_FI_PROF_PIPE_TENSOR_UTIL_RATIO`, and `DCGM_FI_PROF_DRAM_UTIL_RATIO` are **`0/120` (`0.0%`)**; `DCGM_FI_DEV_FB_USED` and `DCGM_FI_DEV_FB_FREE` are **`120/120` (`100.0%`)**.
- **Replay proof (`go run ./cmd/replay -file testdata/colab_t4_probe/t4_trace.csv -debounce 2`)**: emits `unknown 120 (100.0%)`, `raw=0, debounced=0` — confirming missing profiling counters never get mislabeled as `idle`.
- **Per-phase `nvidia-smi` telemetry** (min / median / max from `REPORT.md`):
  - `idle_before` (20): VRAM `3.0 / 3.0 / 3.0` MiB, `util.gpu` `0.0%`, Power `10.4 / 10.8 / 12.4` W
  - `kv_pinned_standby` (24, `6663.5` MiB FP16 buffer): VRAM `6769.0` MiB, `util.gpu` `0.0%`, Power `28.8 / 29.2 / 30.0` W
  - `memory_bound_decode` (28): VRAM `6837.0` MiB, `util.gpu` `74.0 / 84.0 / 88.0%`, Power `57.8 / 67.7 / 72.6` W
  - `compute_bound_prefill` (29): VRAM `6965.0` MiB, `util.gpu` `87.0 / 99.0 / 99.0%`, Power `47.2 / 65.9 / 67.3` W
  - `idle_after` (19): VRAM `6899.0` MiB, `util.gpu` `0.0%`, Power `32.6 / 33.3 / 37.3` W *(second pinned-standby window rather than post-free idle: local Python refs `buf`/`a`/`b` stayed in scope until function exit; raw logs kept immutable, scoping fixed in notebook for future re-runs)*
  - Clock & `util.mem` notes (`nvidia_smi_query.csv`; P-state not logged): `idle_before` SM `300 MHz` / mem `405 MHz` / `util.mem` `0%`; `kv_pinned_standby` SM `585 MHz` / mem `5000 MHz` / `util.mem` `0%`; `memory_bound_decode` SM `1215 MHz` median / mem `5000 MHz` / `util.mem` `94.0%` median / temp `67°C` median; `compute_bound_prefill` SM `495 MHz` median / mem `5000 MHz` / `util.mem` `35.0%` median / temp `77°C` median.

## Optional GPU Trace Collector (Local / GPU VM)
```bash
# Run in a GPU session during an idle -> load -> idle pass (writes blank profiling columns if dcgmi is unavailable):
python3 scripts/collect_gpu_trace.py -o traces/run.csv -n 60 -i 1.0
go run ./cmd/replay -file traces/run.csv
```
