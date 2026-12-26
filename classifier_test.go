package classifier

import (
	"math"
	"testing"
)

func fptr(v float64) *float64 { return &v }

// All test inputs below are explicitly synthetic fixture values used to verify
// state-transition logic, fallback naming, and sanitization — NOT real GPU benchmarks.
func TestClassify_SyntheticFixtures(t *testing.T) {
	th := DefaultThresholds()

	cases := []struct {
		name   string
		sample Sample
		want   State
	}{
		{
			name:   "missing GR_ENGINE returns unknown",
			sample: Sample{},
			want:   StateUnknown,
		},
		{
			name:   "NaN GR_ENGINE returns unknown (never idle)",
			sample: Sample{GREngineActive: fptr(math.NaN())},
			want:   StateUnknown,
		},
		{
			name:   "posInf GR_ENGINE returns unknown",
			sample: Sample{GREngineActive: fptr(math.Inf(1))},
			want:   StateUnknown,
		},
		{
			name:   "negInf GR_ENGINE returns unknown",
			sample: Sample{GREngineActive: fptr(math.Inf(-1))},
			want:   StateUnknown,
		},
		{
			name:   "synthetic idle with low VRAM",
			sample: Sample{GREngineActive: fptr(0.01), VRAMUsedRatio: fptr(0.10)},
			want:   StateIdle,
		},
		{
			name:   "synthetic kv_pinned_standby with high VRAM",
			sample: Sample{GREngineActive: fptr(0.01), VRAMUsedRatio: fptr(0.75)},
			want:   StateKVPinnedStandby,
		},
		{
			name:   "synthetic memory_bound_decode (high GR, high DRAM, zero tensor)",
			sample: Sample{GREngineActive: fptr(0.92), DRAMActive: fptr(0.85), TensorActive: fptr(0.0)},
			want:   StateMemoryBoundDecode,
		},
		{
			name:   "synthetic compute_bound (high GR, active tensor)",
			sample: Sample{GREngineActive: fptr(0.98), DRAMActive: fptr(0.78), TensorActive: fptr(0.16)},
			want:   StateComputeBound,
		},
		{
			name:   "high GR without optional tensor/DRAM degrades to unknown",
			sample: Sample{GREngineActive: fptr(0.90)},
			want:   StateUnknown,
		},
		{
			name:   "boundary: GR exactly at ActiveGRMin enters active path",
			sample: Sample{GREngineActive: fptr(th.ActiveGRMin), TensorActive: fptr(th.TensorActiveMin)},
			want:   StateComputeBound,
		},
		{
			name:   "boundary: VRAM exactly at VRAMStandbyMin enters kv_pinned_standby",
			sample: Sample{GREngineActive: fptr(0.0), VRAMUsedRatio: fptr(th.VRAMStandbyMin)},
			want:   StateKVPinnedStandby,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := Classify(tc.sample, th)
			if got.State != tc.want {
				t.Fatalf("Classify() state = %q (%s), want %q", got.State, got.Reason, tc.want)
			}
			if got.Reason == "" {
				t.Fatalf("expected non-empty Reason for state %q", got.State)
			}
		})
	}
}

func TestResolveGREngine_Fallback(t *testing.T) {
	rawLegacy := map[string]*float64{
		MetricGREngineActiveLegacy: fptr(0.42),
	}
	v, name, ok := ResolveGREngine(rawLegacy)
	if !ok || name != MetricGREngineActiveLegacy || v != 0.42 {
		t.Fatalf("expected legacy fallback 0.42, got (%v, %q, %v)", v, name, ok)
	}

	rawBoth := map[string]*float64{
		MetricGREngineActiveLegacy: fptr(0.10),
		MetricGREngineUtilRatio:    fptr(0.88),
	}
	v, name, ok = ResolveGREngine(rawBoth)
	if !ok || name != MetricGREngineUtilRatio || v != 0.88 {
		t.Fatalf("expected 4.9.0+ metric preference 0.88, got (%v, %q, %v)", v, name, ok)
	}

	rawInf := map[string]*float64{
		MetricGREngineUtilRatio:    fptr(math.Inf(1)),
		MetricGREngineActiveLegacy: fptr(0.35),
	}
	v, name, ok = ResolveGREngine(rawInf)
	if !ok || name != MetricGREngineActiveLegacy || v != 0.35 {
		t.Fatalf("expected fallback past +Inf to legacy 0.35, got (%v, %q, %v)", v, name, ok)
	}
}

func TestSampleFromMetricMap_VRAMRatio(t *testing.T) {
	raw := map[string]*float64{
		MetricGREngineUtilRatio: fptr(0.0),
		MetricFBUsed:            fptr(15000),
		MetricFBFree:            fptr(5000),
	}
	s := SampleFromMetricMap(raw)
	res := Classify(s, DefaultThresholds())
	if res.State != StateKVPinnedStandby {
		t.Fatalf("expected kv_pinned_standby from synthetic VRAM 15000/20000, got %q (%s)", res.State, res.Reason)
	}
}
