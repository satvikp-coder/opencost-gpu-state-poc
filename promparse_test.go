package classifier

import (
	"math"
	"strings"
	"testing"
)

func TestParsePromTextAndClassify(t *testing.T) {
	const scrape = `
# HELP DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO Synthetic test fixture metric
# TYPE DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO gauge
DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO{gpu="0",UUID="GPU-000",Hostname="node-a"} 0.01
DCGM_FI_PROF_PIPE_TENSOR_UTIL_RATIO{gpu="0",UUID="GPU-000",Hostname="node-a"} 0.00
DCGM_FI_PROF_DRAM_UTIL_RATIO{gpu="0",UUID="GPU-000",Hostname="node-a"} 0.01
DCGM_FI_DEV_FB_USED{gpu="0",UUID="GPU-000",Hostname="node-a"} 500
DCGM_FI_DEV_FB_FREE{gpu="0",UUID="GPU-000",Hostname="node-a"} 23500

DCGM_FI_PROF_GR_ENGINE_ACTIVE{gpu="1",UUID="GPU-111",Hostname="node-b"} 0.92
DCGM_FI_PROF_PIPE_TENSOR_UTIL_RATIO{gpu="1",UUID="GPU-111",Hostname="node-b"} 0.01
DCGM_FI_PROF_DRAM_UTIL_RATIO{gpu="1",UUID="GPU-111",Hostname="node-b"} 0.72
DCGM_FI_DEV_FB_USED{gpu="1",UUID="GPU-111",Hostname="node-b"} 18000
DCGM_FI_DEV_FB_FREE{gpu="1",UUID="GPU-111",Hostname="node-b"} 6000

DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO{gpu="2",UUID="GPU-222",Hostname="node-c"} NaN
DCGM_FI_PROF_GR_ENGINE_ACTIVE{gpu="2",UUID="GPU-222",Hostname="node-c"} +Inf
# EOF
`
	samples, err := ParsePromText(strings.NewReader(scrape))
	if err != nil {
		t.Fatalf("ParsePromText failed: %v", err)
	}
	if len(samples) != 12 {
		t.Fatalf("expected 12 samples, got %d", len(samples))
	}

	gpus := GroupPromSamplesByGPU(samples)
	if len(gpus) != 3 {
		t.Fatalf("expected 3 GPUs, got %d", len(gpus))
	}

	th := DefaultThresholds()
	got0 := Classify(gpus[0].Sample(), th)
	if got0.State != StateIdle {
		t.Errorf("GPU-000: expected %s, got %s (%s)", StateIdle, got0.State, got0.Reason)
	}
	got1 := Classify(gpus[1].Sample(), th)
	if got1.State != StateMemoryBoundDecode {
		t.Errorf("GPU-111: expected %s, got %s (%s)", StateMemoryBoundDecode, got1.State, got1.Reason)
	}
	got2 := Classify(gpus[2].Sample(), th)
	if got2.State != StateUnknown {
		t.Errorf("GPU-222: expected %s, got %s (%s)", StateUnknown, got2.State, got2.Reason)
	}
	if !math.IsNaN(samples[10].Value) || !math.IsInf(samples[11].Value, 1) {
		t.Errorf("expected NaN and +Inf to be parsed faithfully")
	}
}
