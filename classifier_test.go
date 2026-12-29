package classifier

import (
	"math"
	"strings"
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

func TestClassify_DecoderSignal(t *testing.T) {
	th := DefaultThresholds()
	cases := []struct {
		name        string
		sample      Sample
		want        State
		wantDecoder DecoderStatus
	}{
		{"missing GR + active decoder stays unknown", Sample{DecoderUtil: fptr(0.9)}, StateUnknown, DecoderActive},
		{"idle + active decoder", Sample{GREngineActive: fptr(0.01), VRAMUsedRatio: fptr(0.1), DecoderUtil: fptr(0.5)}, StateVideoDecode, DecoderActive},
		{"idle without VRAM + active decoder", Sample{GREngineActive: fptr(0.01), DecoderUtil: fptr(0.5)}, StateVideoDecode, DecoderActive},
		{"kv_pinned_standby + active decoder", Sample{GREngineActive: fptr(0.01), VRAMUsedRatio: fptr(0.8), DecoderUtil: fptr(0.5)}, StateVideoDecode, DecoderActive},
		{"unknown compute + active decoder", Sample{GREngineActive: fptr(0.5), DecoderUtil: fptr(0.5)}, StateVideoDecode, DecoderActive},
		{"compute_bound wins", Sample{GREngineActive: fptr(0.9), TensorActive: fptr(0.5), DecoderUtil: fptr(0.5)}, StateComputeBound, DecoderActive},
		{"memory_bound_decode wins", Sample{GREngineActive: fptr(0.9), DRAMActive: fptr(0.7), DecoderUtil: fptr(0.5)}, StateMemoryBoundDecode, DecoderActive},
		{"idle decoder leaves idle", Sample{GREngineActive: fptr(0.01), DecoderUtil: fptr(0.0)}, StateIdle, DecoderIdle},
		{"decoder just below cutoff", Sample{GREngineActive: fptr(0.01), DecoderUtil: fptr(0.0499)}, StateIdle, DecoderIdle},
		{"exact cutoff is active", Sample{GREngineActive: fptr(0.01), DecoderUtil: fptr(0.05)}, StateVideoDecode, DecoderActive},
		{"decoder unknown (nil)", Sample{GREngineActive: fptr(0.01)}, StateIdle, DecoderUnknown},
		{"decoder unknown (NaN)", Sample{GREngineActive: fptr(0.01), DecoderUtil: fptr(math.NaN())}, StateIdle, DecoderUnknown},
		{"light decode x8 (GR 0.026, dec 0.076)", Sample{GREngineActive: fptr(0.026), DecoderUtil: fptr(0.076)}, StateVideoDecode, DecoderActive},
		{"full-speed decode x4 (GR 0.277, DRAM 0.205, tensor 0, dec 0.983)", Sample{GREngineActive: fptr(0.277), DRAMActive: fptr(0.205), TensorActive: fptr(0), DecoderUtil: fptr(0.983)}, StateVideoDecode, DecoderActive},
		{"LLM prefill with light decoder (GR 0.998, tensor 0.93, dec 0.128)", Sample{GREngineActive: fptr(0.998), TensorActive: fptr(0.93), DecoderUtil: fptr(0.128)}, StateComputeBound, DecoderActive},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := Classify(tc.sample, th)
			if res.State != tc.want || res.Decoder != tc.wantDecoder {
				t.Fatalf("got state=%s decoder=%s (%s), want state=%s decoder=%s", res.State, res.Decoder, res.Reason, tc.want, tc.wantDecoder)
			}
			if tc.wantDecoder != DecoderUnknown && tc.sample.DecoderUtil != nil && res.DecoderUtil != *tc.sample.DecoderUtil {
				t.Fatalf("DecoderUtil = %v, want %v", res.DecoderUtil, *tc.sample.DecoderUtil)
			}
		})
	}

	res := Classify(Sample{GREngineActive: fptr(0.01), VRAMUsedRatio: fptr(0.8), DecoderUtil: fptr(0.5)}, th)
	for _, want := range []string{"0.50", "0.05", string(StateKVPinnedStandby)} {
		if !strings.Contains(res.Reason, want) {
			t.Fatalf("reason %q should mention %q", res.Reason, want)
		}
	}
}

func TestClassify_DecoderDisabledByZeroThreshold(t *testing.T) {
	for _, min := range []float64{0, -0.1} {
		th := DefaultThresholds()
		th.DecoderActiveMin = min
		s := Sample{GREngineActive: fptr(0.01), VRAMUsedRatio: fptr(0.1), DecoderUtil: fptr(0.99)}
		res := Classify(s, th)
		if res.Decoder != DecoderUnknown || res.State != StateIdle {
			t.Fatalf("min=%v: got state=%s decoder=%s, want idle/unknown", min, res.State, res.Decoder)
		}
	}
	// A Thresholds literal that predates the new field must not mark every GPU active.
	old := Thresholds{ActiveGRMin: 0.10, VRAMStandbyMin: 0.40, TensorActiveMin: 0.05, DRAMActiveMin: 0.30}
	res := Classify(Sample{GREngineActive: fptr(0.0), DecoderUtil: fptr(0.0)}, old)
	if res.Decoder != DecoderUnknown || res.State != StateIdle {
		t.Fatalf("legacy literal: got state=%s decoder=%s", res.State, res.Decoder)
	}
}

func TestClassify_NoDecoderMatchesV04(t *testing.T) {
	th := DefaultThresholds()
	samples := []Sample{
		{},
		{GREngineActive: fptr(math.NaN())},
		{GREngineActive: fptr(0.0)},
		{GREngineActive: fptr(0.0), VRAMUsedRatio: fptr(0.9)},
		{GREngineActive: fptr(0.0), VRAMUsedRatio: fptr(0.1)},
		{GREngineActive: fptr(0.5), TensorActive: fptr(0.2)},
		{GREngineActive: fptr(0.5), DRAMActive: fptr(0.6)},
		{GREngineActive: fptr(0.5)},
	}
	for i, s := range samples {
		want := classifyCompute(s, th)
		got := Classify(s, th)
		if got.State != want.State || got.Reason != want.Reason || got.Decoder != DecoderUnknown {
			t.Fatalf("sample %d: got %+v, want compute result %+v with decoder unknown", i, got, want)
		}
	}
}
