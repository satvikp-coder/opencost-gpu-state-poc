package classifier

import (
	"math"
	"testing"
)

func TestAblateMissingProfCounters_DowngradesToUnknownNotIdle(t *testing.T) {
	// Older GPU / MIG / restricted profiling: only DEV_GPU_UTIL, FB_USED, POWER_USAGE exist.
	// GR_ENGINE / TENSOR / DRAM profiling counters are absent.
	res := RunMissingProfAblation()
	if res.FalseIdleCount != 0 {
		t.Fatalf("missing DCGM_FI_PROF_* must never produce false idle, got %d false idles", res.FalseIdleCount)
	}
	if res.UnknownCount != res.TotalSamples {
		t.Fatalf("expected all %d samples without DCGM_FI_PROF_* to be unknown, got %d", res.TotalSamples, res.UnknownCount)
	}
}

func TestAblateScrapeIntervals_ReportsFlipAndErrorRates(t *testing.T) {
	rows := RunScrapeJitterAblation([]int{15, 30, 60}, []int{1, 3, 10})
	if len(rows) != 9 {
		t.Fatalf("expected 3x3 = 9 ablation rows, got %d", len(rows))
	}
	for _, r := range rows {
		if math.IsNaN(r.FlipRate) || math.IsNaN(r.FalseIdlePct) || math.IsNaN(r.FalseBusyPct) {
			t.Fatalf("NaN metric in ablation row: %+v", r)
		}
		if r.FalseIdlePct < 0 || r.FalseIdlePct > 100 || r.FalseBusyPct < 0 || r.FalseBusyPct > 100 {
			t.Fatalf("out-of-range percentage in row: %+v", r)
		}
	}
}

func TestAblateWaitingPodParity_4615StaysUnknown(t *testing.T) {
	b := RunWaitingPodParityTest(2.0)
	if b.UnknownHours != 2.0 || b.IdleHours != 0 {
		t.Fatalf("#4615 waiting pod with GPUHours=2.0 and no DCGM must stay unknown, got %+v", b)
	}
}

func TestAblateMixedMultiGPU_NoCrossNodeSmearing(t *testing.T) {
	// GPU 0: asymmetric NCCL spin-wait / active decode; GPU 1: truly idle.
	results := RunMixedMultiGPUCase(DefaultThresholds())
	gpu0 := results["GPU-0"]
	gpu1 := results["GPU-1"]
	if gpu0.State == StateIdle {
		t.Fatalf("expected active GPU-0 not to be smeared to idle, got %+v", gpu0)
	}
	if gpu1.State != StateIdle {
		t.Fatalf("expected idle GPU-1 to stay idle without smearing from GPU-0, got %+v", gpu1)
	}
}
