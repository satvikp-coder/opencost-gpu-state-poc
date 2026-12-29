package classifier

import "fmt"

// State represents the operational busy/idle classification of a GPU workload.
type State string

const (
	StateUnknown           State = "unknown"
	StateIdle              State = "idle"
	StateKVPinnedStandby   State = "kv_pinned_standby"
	StateMemoryBoundDecode State = "memory_bound_decode"
	StateComputeBound      State = "compute_bound"
	StateVideoDecode       State = "video_decode" // NVDEC, not LLM token decode (memory_bound_decode)
)

// DecoderStatus is the NVDEC axis, reported beside the four compute states.
type DecoderStatus string

const (
	DecoderUnknown DecoderStatus = "unknown"
	DecoderIdle    DecoderStatus = "idle"
	DecoderActive  DecoderStatus = "active"
)

// Thresholds defines configurable classification cutoffs.
// IMPORTANT: Default values are uncalibrated hypotheses to be tuned against
// real LLM inference and training workloads during LFX Mentorship 2027 Term 1.
type Thresholds struct {
	ActiveGRMin     float64
	VRAMStandbyMin  float64
	TensorActiveMin float64
	DRAMActiveMin   float64

	// DecoderActiveMin is the NVDEC utilization (0-1) at or above which the
	// decoder counts as active. Uncalibrated. A value <= 0 disables decoder
	// evaluation, so a Thresholds literal written before v0.5 never marks every
	// GPU as decoding.
	DecoderActiveMin float64
}

// DefaultThresholds returns conservative, uncalibrated starting hypotheses.
func DefaultThresholds() Thresholds {
	return Thresholds{
		ActiveGRMin:     0.10,
		VRAMStandbyMin:  0.40,
		TensorActiveMin: 0.05,
		DRAMActiveMin:   0.30,

		DecoderActiveMin: 0.05,
	}
}

// Result holds the classified state and a short human-readable explanation.
type Result struct {
	State  State
	Reason string

	Decoder     DecoderStatus
	DecoderUtil float64 // valid only when Decoder != DecoderUnknown
}

// Classify assigns one of the four compute states, StateVideoDecode, or StateUnknown.
// Missing or non-finite required inputs never produce StateIdle (matching opencost#4498/#4532).
//
// The decoder is evaluated on its own axis (Result.Decoder). An active decoder
// turns idle, kv_pinned_standby and unknown into video_decode, but only when the
// GR engine reading is valid; compute_bound and memory_bound_decode win.
func Classify(s Sample, th Thresholds) Result {
	res := classifyCompute(s, th)

	res.Decoder = DecoderUnknown
	if dec, ok := SanitizeFloat(s.DecoderUtil); ok && th.DecoderActiveMin > 0 {
		res.DecoderUtil = dec
		if dec >= th.DecoderActiveMin {
			res.Decoder = DecoderActive
		} else {
			res.Decoder = DecoderIdle
		}
	}

	_, grOK := SanitizeFloat(s.GREngineActive)
	if res.Decoder == DecoderActive && grOK {
		switch res.State {
		case StateIdle, StateKVPinnedStandby, StateUnknown:
			res.Reason = fmt.Sprintf("NVDEC %.2f >= %.2f replaces %s (%s)", res.DecoderUtil, th.DecoderActiveMin, res.State, res.Reason)
			res.State = StateVideoDecode
		}
	}
	return res
}

func classifyCompute(s Sample, th Thresholds) Result {
	gr, ok := SanitizeFloat(s.GREngineActive)
	if !ok {
		return Result{
			State:  StateUnknown,
			Reason: "missing or non-finite GR_ENGINE metric (gpuUsageAvailable=false)",
		}
	}

	tensor, hasTensor := SanitizeFloat(s.TensorActive)
	dram, hasDRAM := SanitizeFloat(s.DRAMActive)
	vram, hasVRAM := SanitizeFloat(s.VRAMUsedRatio)

	if gr < th.ActiveGRMin {
		if hasVRAM && vram >= th.VRAMStandbyMin {
			return Result{
				State:  StateKVPinnedStandby,
				Reason: fmt.Sprintf("GR_ENGINE %.2f < %.2f with VRAM ratio %.2f >= %.2f", gr, th.ActiveGRMin, vram, th.VRAMStandbyMin),
			}
		}
		if hasVRAM {
			return Result{
				State:  StateIdle,
				Reason: fmt.Sprintf("GR_ENGINE %.2f < %.2f and VRAM ratio %.2f < %.2f", gr, th.ActiveGRMin, vram, th.VRAMStandbyMin),
			}
		}
		return Result{
			State:  StateIdle,
			Reason: fmt.Sprintf("GR_ENGINE %.2f < %.2f (VRAM ratio unavailable)", gr, th.ActiveGRMin),
		}
	}

	// GPU engine is active; distinguish compute-bound vs memory-bound when optional counters exist.
	if hasTensor && tensor >= th.TensorActiveMin {
		return Result{
			State:  StateComputeBound,
			Reason: fmt.Sprintf("GR_ENGINE %.2f >= %.2f and TENSOR %.2f >= %.2f", gr, th.ActiveGRMin, tensor, th.TensorActiveMin),
		}
	}
	if hasDRAM && dram >= th.DRAMActiveMin && (!hasTensor || tensor < th.TensorActiveMin) {
		return Result{
			State:  StateMemoryBoundDecode,
			Reason: fmt.Sprintf("GR_ENGINE %.2f >= %.2f, DRAM %.2f >= %.2f, TENSOR low/absent", gr, th.ActiveGRMin, dram, th.DRAMActiveMin),
		}
	}

	// Graceful degradation: engine is active but optional tensor/DRAM counters are missing or inconclusive.
	return Result{
		State:  StateUnknown,
		Reason: fmt.Sprintf("GR_ENGINE %.2f >= %.2f but optional TENSOR/DRAM counters missing or below thresholds", gr, th.ActiveGRMin),
	}
}
