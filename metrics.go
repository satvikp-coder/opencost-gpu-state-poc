package classifier

import "math"

// Metric names, checked against etc/default-counters.csv in dcgm-exporter at
// tags 4.8.4, 4.9.0 and 4.10.0 (see README for the table):
//
//	signal      <= 4.8.4                          >= 4.9.0
//	GR engine   DCGM_FI_PROF_GR_ENGINE_ACTIVE     DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO
//	tensor      DCGM_FI_PROF_PIPE_TENSOR_ACTIVE   DCGM_FI_PROF_TENSOR_UTIL_RATIO
//	DRAM        DCGM_FI_PROF_DRAM_ACTIVE          DCGM_FI_PROF_DRAM_UTIL_RATIO
//	framebuffer DCGM_FI_DEV_FB_USED/_FREE (MiB)   DCGM_FI_DEV_FB_USED_BYTES/_FREE_BYTES
//	decoder     DCGM_FI_DEV_DEC_UTIL (percent)    DCGM_FI_DEV_DEC_UTIL_RATIO (0-1)
const (
	MetricGREngineActiveLegacy = "DCGM_FI_PROF_GR_ENGINE_ACTIVE"
	MetricGREngineUtilRatio    = "DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO"

	// MetricTensorUtilRatio is a last-resort alias kept because the v0.1-v0.4
	// fixtures and the Colab CSV header use it. No checked default counter file
	// (4.8.4, 4.9.0, 4.10.0) contains this name.
	MetricTensorUtilRatio = "DCGM_FI_PROF_PIPE_TENSOR_UTIL_RATIO"

	MetricDRAMUtilRatio     = "DCGM_FI_PROF_DRAM_UTIL_RATIO"
	MetricFBUsed            = "DCGM_FI_DEV_FB_USED"
	MetricFBFree            = "DCGM_FI_DEV_FB_FREE"
	MetricDecoderUtilLegacy = "DCGM_FI_DEV_DEC_UTIL"

	MetricDecoderUtilRatio   = "DCGM_FI_DEV_DEC_UTIL_RATIO"      // >= 4.9.0, 0-1
	MetricTensorUtilRatioV49 = "DCGM_FI_PROF_TENSOR_UTIL_RATIO"  // >= 4.9.0
	MetricTensorActiveLegacy = "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE" // <= 4.8.4
	MetricDRAMActiveLegacy   = "DCGM_FI_PROF_DRAM_ACTIVE"        // <= 4.8.4
	MetricFBUsedBytes        = "DCGM_FI_DEV_FB_USED_BYTES"       // >= 4.9.0
	MetricFBFreeBytes        = "DCGM_FI_DEV_FB_FREE_BYTES"       // >= 4.9.0
)

// SanitizeFloat converts nil, NaN, +Inf, and -Inf into (0, false),
// matching opencost#4498 (nil = unavailable) and opencost#4532 (non-finite -> nil).
func SanitizeFloat(v *float64) (float64, bool) {
	if v == nil || math.IsNaN(*v) || math.IsInf(*v, 0) {
		return 0, false
	}
	return *v, true
}

// firstValid returns the first name in names whose value passes SanitizeFloat.
func firstValid(raw map[string]*float64, names ...string) (float64, string, bool) {
	for _, n := range names {
		if v, ok := SanitizeFloat(raw[n]); ok {
			return v, n, true
		}
	}
	return 0, "", false
}

// ResolveGREngine selects the graphics-engine active ratio from a raw metric map,
// preferring dcgm-exporter 4.9.0+ (GR_ENGINE_UTIL_RATIO) and falling back to the
// legacy name (GR_ENGINE_ACTIVE) used by OpenCost today.
func ResolveGREngine(raw map[string]*float64) (float64, string, bool) {
	return firstValid(raw, MetricGREngineUtilRatio, MetricGREngineActiveLegacy)
}

// ResolveTensor selects the tensor-pipe ratio: 4.9.0+ name, legacy name, then the
// old PIPE_TENSOR_UTIL_RATIO alias.
func ResolveTensor(raw map[string]*float64) (float64, string, bool) {
	return firstValid(raw, MetricTensorUtilRatioV49, MetricTensorActiveLegacy, MetricTensorUtilRatio)
}

// ResolveDRAM selects the DRAM-active ratio: 4.9.0+ name, then the legacy name.
func ResolveDRAM(raw map[string]*float64) (float64, string, bool) {
	return firstValid(raw, MetricDRAMUtilRatio, MetricDRAMActiveLegacy)
}

// ResolveDecoderUtil returns NVDEC utilization as a 0-1 ratio. The unit comes
// from the metric NAME only, never from the value (0.5 is valid in both units):
// the _RATIO name is used as is, the legacy name is a percentage and is divided
// by 100. A value outside [0, 1] after scaling is unavailable and the next name
// is tried.
func ResolveDecoderUtil(raw map[string]*float64) (float64, string, bool) {
	if v, ok := SanitizeFloat(raw[MetricDecoderUtilRatio]); ok && v >= 0 && v <= 1 {
		return v, MetricDecoderUtilRatio, true
	}
	if v, ok := SanitizeFloat(raw[MetricDecoderUtilLegacy]); ok {
		if v /= 100; v >= 0 && v <= 1 {
			return v, MetricDecoderUtilLegacy, true
		}
	}
	return 0, "", false
}

// ResolveVRAMRatio returns used/(used+free). It uses the bytes pair (4.9.0+)
// when both values are valid and the sum is positive, otherwise the MiB pair.
// It never mixes one value from each pair.
func ResolveVRAMRatio(raw map[string]*float64) (float64, bool) {
	pairs := [][2]string{
		{MetricFBUsedBytes, MetricFBFreeBytes},
		{MetricFBUsed, MetricFBFree},
	}
	for _, p := range pairs {
		used, usedOK := SanitizeFloat(raw[p[0]])
		free, freeOK := SanitizeFloat(raw[p[1]])
		if usedOK && freeOK && used >= 0 && free >= 0 && used+free > 0 {
			return used / (used + free), true
		}
	}
	return 0, false
}

// Sample holds sanitized, optional GPU utilization signals (all ratios in [0, 1]).
type Sample struct {
	GREngineActive *float64 // GR_ENGINE_UTIL_RATIO (4.9.0+) or GR_ENGINE_ACTIVE (legacy)
	TensorActive   *float64 // optional; see ResolveTensor for accepted names
	DRAMActive     *float64 // optional; see ResolveDRAM for accepted names
	VRAMUsedRatio  *float64 // optional FB used / (used + free)
	DecoderUtil    *float64 // NVDEC utilization, 0-1
}

// SampleFromMetricMap builds a Sample from raw Prometheus/collector metric names.
func SampleFromMetricMap(raw map[string]*float64) Sample {
	var s Sample
	if gr, _, ok := ResolveGREngine(raw); ok {
		s.GREngineActive = &gr
	}
	if t, _, ok := ResolveTensor(raw); ok {
		s.TensorActive = &t
	}
	if d, _, ok := ResolveDRAM(raw); ok {
		s.DRAMActive = &d
	}
	if r, ok := ResolveVRAMRatio(raw); ok {
		s.VRAMUsedRatio = &r
	}
	if dec, _, ok := ResolveDecoderUtil(raw); ok {
		s.DecoderUtil = &dec
	}
	return s
}
