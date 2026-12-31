package classifier

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// GPUStateBreakdown mirrors an optional, additive annotation alongside OpenCost's
// Allocation.GPUHours without mutating GPUHours or GPUCost.
// Conservation invariant: ActiveHours + StandbyHours + IdleHours + UnknownHours == GPUHours (within 1e-9).
type GPUStateBreakdown struct {
	GPUHours     float64 `json:"gpuHours"`
	ActiveHours  float64 `json:"activeHours"`
	StandbyHours float64 `json:"standbyHours"`
	IdleHours    float64 `json:"idleHours"`
	UnknownHours float64 `json:"unknownHours"`
}

// Total returns the sum of the four mutually exclusive state-hour buckets.
func (b GPUStateBreakdown) Total() float64 {
	return b.ActiveHours + b.StandbyHours + b.IdleHours + b.UnknownHours
}

// AllocationLabels holds bounded, low-cardinality OpenCost allocation identifiers.
type AllocationLabels struct {
	Cluster   string
	Namespace string
	Pod       string
	Container string
	GPUUUID   string
}

// AnnotateAllocation splits gpuHours evenly across observed states, preserving
// missing/empty telemetry in UnknownHours rather than inventing IdleHours savings.
// Non-finite or negative gpuHours sanitize to 0 (matching opencost#4498/#4532).
func AnnotateAllocation(gpuHours float64, states []State) GPUStateBreakdown {
	if math.IsNaN(gpuHours) || math.IsInf(gpuHours, 0) || gpuHours <= 0 {
		return GPUStateBreakdown{}
	}
	if len(states) == 0 {
		return GPUStateBreakdown{
			GPUHours:     gpuHours,
			UnknownHours: gpuHours,
		}
	}

	var active, standby, idle, unknown int
	for _, st := range states {
		switch st {
		case StateComputeBound, StateMemoryBoundDecode, StateVideoDecode:
			active++
		case StateKVPinnedStandby:
			standby++
		case StateIdle:
			idle++
		default:
			unknown++
		}
	}

	n := float64(len(states))
	b := GPUStateBreakdown{
		GPUHours:     gpuHours,
		ActiveHours:  gpuHours * float64(active) / n,
		StandbyHours: gpuHours * float64(standby) / n,
		IdleHours:    gpuHours * float64(idle) / n,
		UnknownHours: gpuHours * float64(unknown) / n,
	}
	return b
}

// escapePromLabel escapes backslashes, double quotes, and newlines for Prometheus exposition text.
func escapePromLabel(v string) string {
	v = strings.ReplaceAll(v, `\`, `\\`)
	v = strings.ReplaceAll(v, `"`, `\"`)
	v = strings.ReplaceAll(v, "\n", `\n`)
	return v
}

// FormatPrometheusMetrics emits 4 deterministic Prometheus gauge lines
// (active, standby, idle, unknown) using bounded allocation labels only.
func FormatPrometheusMetrics(labels AllocationLabels, b GPUStateBreakdown) string {
	base := []string{
		fmt.Sprintf(`cluster="%s"`, escapePromLabel(labels.Cluster)),
		fmt.Sprintf(`namespace="%s"`, escapePromLabel(labels.Namespace)),
		fmt.Sprintf(`pod="%s"`, escapePromLabel(labels.Pod)),
		fmt.Sprintf(`container="%s"`, escapePromLabel(labels.Container)),
	}
	if labels.GPUUUID != "" {
		base = append(base, fmt.Sprintf(`gpu_uuid="%s"`, escapePromLabel(labels.GPUUUID)))
	}
	baseStr := strings.Join(base, ",")

	rows := []struct {
		state string
		val   float64
	}{
		{"active", b.ActiveHours},
		{"standby", b.StandbyHours},
		{"idle", b.IdleHours},
		{"unknown", b.UnknownHours},
	}
	var out strings.Builder
	for _, r := range rows {
		fmt.Fprintf(&out, "opencost_gpu_state_hours{%s,state=\"%s\"} %s\n",
			baseStr, r.state, strconv.FormatFloat(r.val, 'f', -1, 64))
	}
	return out.String()
}
