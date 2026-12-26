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
)

// Thresholds defines configurable classification cutoffs.
// IMPORTANT: Default values are uncalibrated hypotheses to be tuned against
// real LLM inference and training workloads during LFX Mentorship 2027 Term 1.
type Thresholds struct {
	ActiveGRMin     float64
	VRAMStandbyMin  float64
	TensorActiveMin float64
	DRAMActiveMin   float64
}

// DefaultThresholds returns conservative, uncalibrated starting hypotheses.
func DefaultThresholds() Thresholds {
	return Thresholds{
		ActiveGRMin:     0.10,
		VRAMStandbyMin:  0.40,
		TensorActiveMin: 0.05,
		DRAMActiveMin:   0.30,
	}
}

// Result holds the classified state and a short human-readable explanation.
type Result struct {
	State  State
	Reason string
}

// Classify assigns one of the four operational GPU states or StateUnknown.
// Missing or non-finite required inputs never produce StateIdle (matching opencost#4498/#4532).
func Classify(s Sample, th Thresholds) Result {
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
