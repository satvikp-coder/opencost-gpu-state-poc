# OpenCost #4260 — Standalone 4-State GPU Classifier PoC

Zero-dependency Go prototype illustrating the 4-state GPU busy/idle classification design for [opencost#4260](https://github.com/opencost/opencost/issues/4260) (LFX Mentorship 2027 Term 1).

## Design Links
- **`opencost#4498`**: Treats `nil` / missing metrics as `unknown` (never `idle`).
- **`opencost#4282`**: Prefers `dcgm-exporter` 4.9.0+ `DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO` with fallback to legacy `DCGM_FI_PROF_GR_ENGINE_ACTIVE` (decoder: `DCGM_FI_DEV_DEC_UTIL_RATIO` is a 0-1 ratio, unlike the percentage `DCGM_FI_DEV_DEC_UTIL`).
- **`opencost#4532`**: Treats `NaN`, `+Inf`, and `-Inf` as unavailable (matching `GPUAllocation.SanitizeNaN()`).

## Important Caveats
- Default thresholds in `DefaultThresholds()` are **uncalibrated hypotheses** to tune against real LLM inference and training workloads during LFX benchmarking.
- `testdata/synthetic_llm_trace.csv`, `testdata/synthetic_dcgm_scrape.prom`, `testdata/synthetic_decoder_scrape.prom`, and all unit test inputs are **synthetic fixture values**, not real GPU benchmarks.
- Metric names: see the v0.5 name table below. The v0.1-v0.4 provenance note (tensor/DRAM names "should be confirmed") is superseded by it; names must still be confirmed against the target cluster's live `/metrics`.
- Anti-flap hysteresis (`-debounce N`, default `1`) emits `unknown` immediately and resets any pending transition streak so missing telemetry is never masked as a valid GPU state.
- AI coding tools were used to help scaffold tests and boilerplate; all code, metric names, and test runs were verified locally.

## v0.5: NVDEC signal, metric names, sampling controls
All numbers in this section are either from public recordings cited in the RFC draft or from synthetic generated traces. **No threshold in this repository is calibrated, and no synthetic number is a benchmark of real hardware.**

### Decoder signal and `video_decode`
- `Sample.DecoderUtil` carries NVDEC utilization as a 0-1 ratio. `Result.Decoder` reports `unknown`, `idle` or `active` beside the four compute states. `Thresholds.DecoderActiveMin` defaults to `0.05` (uncalibrated); a value `<= 0` disables decoder evaluation.
- With a valid GR engine reading, an active decoder turns `idle`, `kv_pinned_standby` and `unknown` into `video_decode`. `compute_bound` and `memory_bound_decode` win (the `Decoder` field still shows `active`). A missing GR engine reading stays `unknown` even when the decoder is active.
- **`video_decode` means NVDEC (video decoding hardware). `memory_bound_decode` means LLM token decode.** They are unrelated.
- The unit of the decoder value comes from the metric **name** only: `DCGM_FI_DEV_DEC_UTIL` is a percentage (divided by 100), `DCGM_FI_DEV_DEC_UTIL_RATIO` is already 0-1. A value cannot tell the two apart (`0.5` is valid in both).
- The decoder is not part of any usage or cost figure.

### Metric names (checked against dcgm-exporter `etc/default-counters.csv`, tags 4.8.4, 4.9.0, 4.10.0)
| Signal | <= 4.8.4 | >= 4.9.0 | Read by this PoC |
|---|---|---|---|
| GR engine | `DCGM_FI_PROF_GR_ENGINE_ACTIVE` | `DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO` | both |
| Tensor | `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` | `DCGM_FI_PROF_TENSOR_UTIL_RATIO` | both, plus `DCGM_FI_PROF_PIPE_TENSOR_UTIL_RATIO` as a last-resort alias (in none of the three files; kept for older fixtures) |
| DRAM | `DCGM_FI_PROF_DRAM_ACTIVE` | `DCGM_FI_PROF_DRAM_UTIL_RATIO` | both |
| Framebuffer | `DCGM_FI_DEV_FB_USED` / `_FREE` (MiB) | `DCGM_FI_DEV_FB_USED_BYTES` / `_FREE_BYTES` | both pairs; never one value from each |
| Decoder | `DCGM_FI_DEV_DEC_UTIL` (%) | `DCGM_FI_DEV_DEC_UTIL_RATIO` (0-1) | both |

v0.4 read only some of these, so on a default 4.10.0 exporter the tensor signal and VRAM were missing. Whether a given cluster exports these names still has to be confirmed against its live `/metrics`.

### Three sampling controls (they solve different problems)
| Control | Fixes | Does not fix |
|---|---|---|
| Completeness (`CheckCoverage`) | Dropouts read as idle | Phase error, churn |
| Window (`WindowMean`) | Phase error, when the window covers the scrape interval | Dropouts (it averages what is left), churn from real bursts |
| Hysteresis (`-debounce`) | Short spikes | Phase-locked error (it makes the wrong answer look stable), dropouts |

Order: completeness, then window, then classify, then hysteresis. A quiet state timeline is not evidence of a correct one: hysteresis can stabilise a wrong state. The window and completeness helpers are library functions; `cmd/replay` does not apply them.

### `aliasbench`
```bash
go run ./cmd/aliasbench                 # Markdown tables
go run ./cmd/aliasbench -format json
```
Sweeps every scrape offset over two **synthetic** 1 Hz traces (`SyntheticLockedTrace`: 95 for 12 s of every 30 s; `SyntheticDipsTrace`: 5 for 4 s of every 100 s, else 80) for intervals 5, 15 and 30 s, windows 1, 10 and the interval, and debounce N = 1 and 2. Expected values in `aliasing_test.go` came from an independent Python calculation. The 45% cutoff is illustrative. The output is not a measurement of any GPU.

Decode-probe recordings used in the RFC draft are not copied here (that repository has no licence); see the pinned commit `9e77500` of `ADITYASINGH1206/opencost-gpu-decode-probe`.

## v0.6: Phase-fingerprint synthetic fixtures & known gaps
Fixtures under `testdata/phase_fingerprints/` (tagged `synthetic_from_ishwar170695_report`) are synthetic reconstructions from externally reported summary figures in `opencost/opencost#4260#issuecomment-8210052667` (host-level `dcgmi`/`pynvml`, no Kubernetes). They are **not** raw captured telemetry traces and **not** our own hardware runs.

| Phase (reported summary) | v0.5 output (`debounce=1` / `2`) | What v0.5 gets right | Known blind spot / gap |
|---|---|---|---|
| **H2D weight load** (`GR=0.000`, `pcie_rx~3.80 GB/s`, VRAM `2.0%→31.9%`, `17.6→35.4 W`) | `idle` (`6/6`) | Correctly shows zero GR/SM kernel compute (`0.000`). | **Semantic false `idle`**: v0.5 does not ingest `pcie_rx_bytes`, `power_w`, or `d(VRAM)/dt`, and `31.9% < 0.40` (above `40%`, later rows would flip to `kv_pinned_standby`). |
| **CUDA graph capture** (~10 s, `GR=0.666`, `SM=0.633`, `TENSOR=0.397`, `73.5 W`, `0` reqs) | `compute_bound` (`10/10`) | Correctly shows active GPU SM/Tensor work (`73.5 W`), not `idle`. | **Billing-semantics ambiguity**: indistinguishable from active LLM prefill/serving without non-DCGM request/token context; `SM_ACTIVE` is also ignored. |
| **Warm KV standby** (VRAM `34.8%→88.7%`, `36.5 W`, `GR=0.000`) | `N=1`: `idle=1`, `kv_pinned_standby=5` (`t1`); `N=2`: `idle=2`, `kv_pinned_standby=4` (`t2`) | Cleanly transitions to `kv_pinned_standby` once VRAM ≥ `0.40`. | Early ramp (`34.8% < 0.40`) reports `idle`, and elevated standby power (`36.5 W`) is invisible to v0.5. |
| **Asymmetric NCCL spin-wait** (`2× T4`, `pynvml`, `CAP_SYS_ADMIN` dropped; rank 1: `gpu_util=100%`, `1590 MHz`, `mem_util=0%`, `51.2 W` while rank 0 sleeps `1.5 s`) | `unknown` (`4/4`, `GR_ENGINE=0/4`) | **Honest degradation**: refuses to guess `idle` or `compute_bound` without `DCGM_FI_PROF_*` counters (and stays `unknown` even under a naive `GR=1.00, TENSOR=0, DRAM=0` counterfactual). | Cannot distinguish NCCL spin-wait from missing telemetry (`unknown`) or correlate peer rank 0/rank 1 (`replayCSV` is single-device per file). |

Continuous `ncclAllReduce` with zero math (reported in the same comment at `99% gpu_util`, `4% mem_util`, `54.0/56.5 W`, `1590 MHz`) hits the exact same `unknown` path as the asymmetric spin-wait fixture.

**No classifier logic or diagnostic hint hooks were added in v0.6** (avoiding magic heuristics from `n=1` summary data before raw multi-run 1 Hz traces and `#4260` state-model agreement). Pre-container scheduling (`ImagePullBackOff`, init containers) remains out of scope (`opencost#4615` / `#2960`).

## Usage & Verification
```bash
go vet ./...
go test -v -count=1 ./...
go run ./cmd/replay -file testdata/synthetic_llm_trace.csv -debounce 2
go run ./cmd/replay -file testdata/synthetic_llm_trace.csv -debounce 2 -format json
go run ./cmd/replay -file testdata/synthetic_dcgm_scrape.prom
go run ./cmd/replay -file testdata/colab_t4_probe/t4_trace.csv -debounce 2
go run ./cmd/replay -file testdata/synthetic_decoder_scrape.prom
go run ./cmd/replay -file testdata/phase_fingerprints/h2d_weight_load_synthetic.csv -debounce 2
go run ./cmd/replay -file testdata/phase_fingerprints/cuda_graph_capture_synthetic.csv -debounce 2
go run ./cmd/replay -file testdata/phase_fingerprints/warm_kv_standby_synthetic.csv -debounce 2
go run ./cmd/replay -file testdata/phase_fingerprints/nccl_spin_wait_asymmetric_synthetic.csv -debounce 2
go run ./cmd/aliasbench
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

## v0.7: Unified Replay CLI (`--input`, `--window`, `--compare-baseline`, `--format markdown`, `--strict-input`)

Run directly on either simplified CSV traces (including `synthetic_from_ishwar170695_report`) or Prometheus text exposition (`.prom`):

```bash
go run ./cmd/replay --input testdata/replay/l4_2xt4_synthetic.csv --window 1 --compare-baseline --strict-input --format markdown
go run ./cmd/replay --input testdata/replay/l4_2xt4_synthetic.csv --window 10 --compare-baseline --strict-input --format markdown
go run ./cmd/replay --input testdata/replay/sample_dcgm.prom --compare-baseline --format markdown
```

See `docs/promql-queries.md` for copy-pasteable PromQL queries matching `dcgm-exporter` `<= 4.8.4`, `>= 4.9.0` (`#4282`), and `#4615`'s collector-only `pod_resources_reserved`. Waiting scheduled pods with no DCGM samples always remain `unknown` (per `#4498`), never `idle`.
