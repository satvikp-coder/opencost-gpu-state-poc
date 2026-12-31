package classifier

// MissingProfResult summarizes the fallback test when DCGM_FI_PROF_* counters are absent
// (older GPUs, restricted profiling permissions, or unprivileged MIG slices).
type MissingProfResult struct {
	TotalSamples   int
	UnknownCount   int
	FalseIdleCount int
}

// RunMissingProfAblation feeds realistic non-profiling DCGM/NVML signals
// (DEV_GPU_UTIL, FB_USED, FB_FREE) without any DCGM_FI_PROF_* counters.
func RunMissingProfAblation() MissingProfResult {
	f := func(v float64) *float64 { return &v }
	raws := []map[string]*float64{
		{"DCGM_FI_DEV_GPU_UTIL": f(0), MetricFBUsed: f(512), MetricFBFree: f(14848)},
		{"DCGM_FI_DEV_GPU_UTIL": f(85), MetricFBUsed: f(12000), MetricFBFree: f(3360)},
		{"DCGM_FI_DEV_GPU_UTIL": f(5), MetricFBUsed: f(14000), MetricFBFree: f(1360)},
		{"DCGM_FI_DEV_GPU_UTIL": f(100), MetricFBUsed: f(8000), MetricFBFree: f(7360)},
	}
	th := DefaultThresholds()
	res := MissingProfResult{TotalSamples: len(raws)}
	for _, r := range raws {
		c := Classify(SampleFromMetricMap(r), th)
		if c.State == StateUnknown {
			res.UnknownCount++
		}
		if c.State == StateIdle {
			res.FalseIdleCount++
		}
	}
	return res
}

// ScrapeJitterRow records sensitivity metrics for one (interval, debounceWindow) pair
// on a deterministic 10-minute synthetic duty-cycle trace with a dropped scrape gap.
type ScrapeJitterRow struct {
	IntervalSec    int
	DebounceWindow int
	Samples        int
	Flips          int
	FlipRate       float64
	FalseIdlePct   float64
	FalseBusyPct   float64
}

// RunScrapeJitterAblation evaluates sampling intervals (seconds) and hysteresis
// windows against a deterministic 600s synthetic ground-truth timeline:
//   - 0..199s: compute_bound
//   - 200..209s: brief 10s transient spike to idle
//   - 210..399s: compute_bound (with a dropped scrape at 300..329s)
//   - 400..599s: idle
func RunScrapeJitterAblation(intervalsSec, windows []int) []ScrapeJitterRow {
	th := DefaultThresholds()
	f := func(v float64) *float64 { return &v }
	truthAt := func(t int) State {
		if t >= 400 {
			return StateIdle
		}
		return StateComputeBound
	}
	sampleAt := func(t int) Sample {
		// Simulated dropped telemetry window.
		if t >= 300 && t < 330 {
			return Sample{}
		}
		// Short 10s dip that tests debounce stability.
		if t >= 200 && t < 210 {
			return Sample{GREngineActive: f(0.01), VRAMUsedRatio: f(0.10)}
		}
		if t >= 400 {
			return Sample{GREngineActive: f(0.01), VRAMUsedRatio: f(0.10)}
		}
		return Sample{GREngineActive: f(0.85), TensorActive: f(0.50), VRAMUsedRatio: f(0.75)}
	}

	var rows []ScrapeJitterRow
	for _, iv := range intervalsSec {
		if iv <= 0 {
			continue
		}
		for _, w := range windows {
			deb := NewDebouncer(w)
			var prev State
			samples, flips, falseIdle, falseBusy := 0, 0, 0, 0
			for t := 0; t < 600; t += iv {
				raw := Classify(sampleAt(t), th).State
				got := deb.Apply(raw)
				truth := truthAt(t)
				if samples > 0 && got != prev {
					flips++
				}
				if got == StateIdle && truth != StateIdle {
					falseIdle++
				}
				if (got == StateComputeBound || got == StateMemoryBoundDecode || got == StateVideoDecode) && truth == StateIdle {
					falseBusy++
				}
				prev = got
				samples++
			}
			var flipRate, fiPct, fbPct float64
			if samples > 1 {
				flipRate = float64(flips) / float64(samples-1)
			}
			if samples > 0 {
				fiPct = 100 * float64(falseIdle) / float64(samples)
				fbPct = 100 * float64(falseBusy) / float64(samples)
			}
			rows = append(rows, ScrapeJitterRow{
				IntervalSec:    iv,
				DebounceWindow: w,
				Samples:        samples,
				Flips:          flips,
				FlipRate:       flipRate,
				FalseIdlePct:   fiPct,
				FalseBusyPct:   fbPct,
			})
		}
	}
	return rows
}

// RunWaitingPodParityTest models opencost#4615: a scheduled pod waiting with
// GPUHours > 0 and zero DCGM series must stay unknown, never idle.
func RunWaitingPodParityTest(gpuHours float64) GPUStateBreakdown {
	return AnnotateAllocation(gpuHours, nil)
}

// RunMixedMultiGPUCase classifies two GPUs on the same node independently:
//   - GPU-0: asymmetric active decode / high GR_ENGINE + DRAM (synthesized from #4260 patterns)
//   - GPU-1: truly idle
func RunMixedMultiGPUCase(th Thresholds) map[string]Result {
	f := func(v float64) *float64 { return &v }
	devices := map[string]Sample{
		"GPU-0": {GREngineActive: f(0.92), DRAMActive: f(0.60), TensorActive: f(0.01), VRAMUsedRatio: f(0.82)},
		"GPU-1": {GREngineActive: f(0.00), VRAMUsedRatio: f(0.02)},
	}
	out := make(map[string]Result, len(devices))
	for id, s := range devices {
		out[id] = Classify(s, th)
	}
	return out
}
