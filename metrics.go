package classifier

import "math"

// Canonical metric names verified in OpenCost and dcgm-exporter 4.9.0+/4.10.0 notes:
//   - OpenCost repo (prometheus-source & collector-source): DCGM_FI_PROF_GR_ENGINE_ACTIVE, DCGM_FI_DEV_DEC_UTIL
//   - dcgm-exporter 4.9.0+ rename (opencost#4282): DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO
//   - dcgm-exporter 4.10.0 defaults (noted on opencost#4260): TENSOR_UTIL_RATIO, DRAM_UTIL_RATIO
//   - Note: full DCGM_FI_PROF_* prefixing for 4.10.0 tensor/DRAM/FB metrics should be verified
//     against the target OpenCost GPU cluster's live /metrics output during LFX benchmarking.
const (
	MetricGREngineActiveLegacy = "DCGM_FI_PROF_GR_ENGINE_ACTIVE"
	MetricGREngineUtilRatio    = "DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO"
	MetricTensorUtilRatio      = "DCGM_FI_PROF_PIPE_TENSOR_UTIL_RATIO"
	MetricDRAMUtilRatio        = "DCGM_FI_PROF_DRAM_UTIL_RATIO"
	MetricFBUsed               = "DCGM_FI_DEV_FB_USED"
	MetricFBFree               = "DCGM_FI_DEV_FB_FREE"
	MetricDecoderUtilLegacy    = "DCGM_FI_DEV_DEC_UTIL"
)

// SanitizeFloat converts nil, NaN, +Inf, and -Inf into (0, false),
// matching opencost#4498 (nil = unavailable) and opencost#4532 (non-finite -> nil).
func SanitizeFloat(v *float64) (float64, bool) {
	if v == nil || math.IsNaN(*v) || math.IsInf(*v, 0) {
		return 0, false
	}
	return *v, true
}

// ResolveGREngine selects the graphics-engine active ratio from a raw metric map,
// preferring dcgm-exporter 4.9.0+ (GR_ENGINE_UTIL_RATIO) and falling back to the
// legacy name (GR_ENGINE_ACTIVE) used by OpenCost today.
func ResolveGREngine(raw map[string]*float64) (float64, string, bool) {
	if v, ok := SanitizeFloat(raw[MetricGREngineUtilRatio]); ok {
		return v, MetricGREngineUtilRatio, true
	}
	if v, ok := SanitizeFloat(raw[MetricGREngineActiveLegacy]); ok {
		return v, MetricGREngineActiveLegacy, true
	}
	return 0, "", false
}

// Sample holds sanitized, optional GPU utilization signals (all ratios in [0, 1]).
type Sample struct {
	GREngineActive *float64 // GR_ENGINE_UTIL_RATIO (4.9.0+) or GR_ENGINE_ACTIVE (legacy)
	TensorActive   *float64 // Optional TENSOR_UTIL_RATIO (default in dcgm-exporter 4.10.0)
	DRAMActive     *float64 // Optional DRAM_UTIL_RATIO (default in dcgm-exporter 4.10.0)
	VRAMUsedRatio  *float64 // Optional FB_USED / (FB_USED + FB_FREE)
}

// SampleFromMetricMap builds a Sample from raw Prometheus/collector metric names.
func SampleFromMetricMap(raw map[string]*float64) Sample {
	var s Sample
	if gr, _, ok := ResolveGREngine(raw); ok {
		s.GREngineActive = &gr
	}
	if t, ok := SanitizeFloat(raw[MetricTensorUtilRatio]); ok {
		s.TensorActive = &t
	}
	if d, ok := SanitizeFloat(raw[MetricDRAMUtilRatio]); ok {
		s.DRAMActive = &d
	}
	used, usedOK := SanitizeFloat(raw[MetricFBUsed])
	free, freeOK := SanitizeFloat(raw[MetricFBFree])
	if usedOK && freeOK && (used+free) > 0 {
		ratio := used / (used + free)
		s.VRAMUsedRatio = &ratio
	}
	return s
}
