package classifier

import (
	"math"
	"testing"
)

// Synthetic fixture values; exporter names checked against dcgm-exporter
// etc/default-counters.csv at tags 4.8.4, 4.9.0 and 4.10.0 (see README).

func TestSampleFromMetricMap_Exporter410Names(t *testing.T) {
	raw := map[string]*float64{
		"DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO": fptr(0.98),
		"DCGM_FI_PROF_TENSOR_UTIL_RATIO":    fptr(0.155),
		"DCGM_FI_PROF_DRAM_UTIL_RATIO":      fptr(0.786),
	}
	res := Classify(SampleFromMetricMap(raw), DefaultThresholds())
	if res.State != StateComputeBound {
		t.Fatalf("4.10.0 names: want compute_bound, got %s (%s)", res.State, res.Reason)
	}
}

func TestSampleFromMetricMap_Exporter410VRAMBytes(t *testing.T) {
	raw := map[string]*float64{
		"DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO": fptr(0),
		"DCGM_FI_DEV_FB_USED_BYTES":         fptr(76),
		"DCGM_FI_DEV_FB_FREE_BYTES":         fptr(24),
	}
	res := Classify(SampleFromMetricMap(raw), DefaultThresholds())
	if res.State != StateKVPinnedStandby {
		t.Fatalf("4.10.0 FB bytes at 76%% used: want kv_pinned_standby, got %s (%s)", res.State, res.Reason)
	}
}

func TestSampleFromMetricMap_Exporter484Names(t *testing.T) {
	raw := map[string]*float64{
		"DCGM_FI_PROF_GR_ENGINE_ACTIVE":   fptr(0.98),
		"DCGM_FI_PROF_PIPE_TENSOR_ACTIVE": fptr(0.155),
		"DCGM_FI_PROF_DRAM_ACTIVE":        fptr(0.786),
	}
	res := Classify(SampleFromMetricMap(raw), DefaultThresholds())
	if res.State != StateComputeBound {
		t.Fatalf("4.8.4 names: want compute_bound, got %s (%s)", res.State, res.Reason)
	}
}

func TestResolveVRAMRatio_NeverMixesUnits(t *testing.T) {
	raw := map[string]*float64{
		"DCGM_FI_DEV_FB_USED_BYTES": fptr(76),
		"DCGM_FI_DEV_FB_FREE":       fptr(24),
	}
	if v, ok := ResolveVRAMRatio(raw); ok {
		t.Fatalf("bytes used + MiB free must be unavailable, got %v", v)
	}
	raw = map[string]*float64{
		"DCGM_FI_DEV_FB_USED": fptr(76),
		"DCGM_FI_DEV_FB_FREE": fptr(24),
	}
	if v, ok := ResolveVRAMRatio(raw); !ok || v != 0.76 {
		t.Fatalf("MiB pair: got %v %v", v, ok)
	}
	// bytes pair with zero sum falls back to the MiB pair.
	raw = map[string]*float64{
		"DCGM_FI_DEV_FB_USED_BYTES": fptr(0),
		"DCGM_FI_DEV_FB_FREE_BYTES": fptr(0),
		"DCGM_FI_DEV_FB_USED":       fptr(1),
		"DCGM_FI_DEV_FB_FREE":       fptr(3),
	}
	if v, ok := ResolveVRAMRatio(raw); !ok || v != 0.25 {
		t.Fatalf("zero-sum bytes should fall back to MiB: got %v %v", v, ok)
	}
}

func TestResolveDecoderUtil(t *testing.T) {
	nan, inf, ninf := math.NaN(), math.Inf(1), math.Inf(-1)
	const (
		ratio  = "DCGM_FI_DEV_DEC_UTIL_RATIO"
		legacy = "DCGM_FI_DEV_DEC_UTIL"
	)
	cases := []struct {
		name     string
		raw      map[string]*float64
		want     float64
		wantName string
		wantOK   bool
	}{
		{"legacy percent", map[string]*float64{legacy: fptr(98.3)}, 0.983, legacy, true},
		{"ratio as is", map[string]*float64{ratio: fptr(0.983)}, 0.983, ratio, true},
		{"legacy 0.5 is 0.5 percent", map[string]*float64{legacy: fptr(0.5)}, 0.005, legacy, true},
		{"ratio preferred", map[string]*float64{ratio: fptr(0.2), legacy: fptr(90)}, 0.2, ratio, true},
		{"NaN ratio falls back", map[string]*float64{ratio: fptr(nan), legacy: fptr(50)}, 0.5, legacy, true},
		{"+Inf ratio falls back", map[string]*float64{ratio: fptr(inf), legacy: fptr(50)}, 0.5, legacy, true},
		{"-Inf ratio falls back", map[string]*float64{ratio: fptr(ninf), legacy: fptr(50)}, 0.5, legacy, true},
		{"out of range ratio falls back", map[string]*float64{ratio: fptr(1.2), legacy: fptr(50)}, 0.5, legacy, true},
		{"legacy 150 unavailable", map[string]*float64{legacy: fptr(150)}, 0, "", false},
		{"ratio 1.2 unavailable", map[string]*float64{ratio: fptr(1.2)}, 0, "", false},
		{"negative ratio unavailable", map[string]*float64{ratio: fptr(-0.1)}, 0, "", false},
		{"negative legacy unavailable", map[string]*float64{legacy: fptr(-1)}, 0, "", false},
		{"missing", map[string]*float64{}, 0, "", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, name, ok := ResolveDecoderUtil(tc.raw)
			if ok != tc.wantOK || name != tc.wantName || math.Abs(got-tc.want) > 1e-12 {
				t.Fatalf("got (%v, %q, %v), want (%v, %q, %v)", got, name, ok, tc.want, tc.wantName, tc.wantOK)
			}
		})
	}
}

func TestResolveTensorAndDRAMOrder(t *testing.T) {
	raw := map[string]*float64{
		"DCGM_FI_PROF_TENSOR_UTIL_RATIO":      fptr(0.1),
		"DCGM_FI_PROF_PIPE_TENSOR_ACTIVE":     fptr(0.2),
		"DCGM_FI_PROF_PIPE_TENSOR_UTIL_RATIO": fptr(0.3),
		"DCGM_FI_PROF_DRAM_UTIL_RATIO":        fptr(0.4),
		"DCGM_FI_PROF_DRAM_ACTIVE":            fptr(0.5),
	}
	if v, n, ok := ResolveTensor(raw); !ok || v != 0.1 || n != MetricTensorUtilRatioV49 {
		t.Fatalf("tensor: %v %q %v", v, n, ok)
	}
	delete(raw, MetricTensorUtilRatioV49)
	if v, n, ok := ResolveTensor(raw); !ok || v != 0.2 || n != MetricTensorActiveLegacy {
		t.Fatalf("tensor legacy: %v %q %v", v, n, ok)
	}
	delete(raw, MetricTensorActiveLegacy)
	if v, n, ok := ResolveTensor(raw); !ok || v != 0.3 || n != MetricTensorUtilRatio {
		t.Fatalf("tensor alias: %v %q %v", v, n, ok)
	}
	if v, n, ok := ResolveDRAM(raw); !ok || v != 0.4 || n != MetricDRAMUtilRatio {
		t.Fatalf("dram: %v %q %v", v, n, ok)
	}
	delete(raw, MetricDRAMUtilRatio)
	if v, n, ok := ResolveDRAM(raw); !ok || v != 0.5 || n != MetricDRAMActiveLegacy {
		t.Fatalf("dram legacy: %v %q %v", v, n, ok)
	}
}
