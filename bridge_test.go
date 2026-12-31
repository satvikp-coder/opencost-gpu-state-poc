package classifier

import (
	"math"
	"strings"
	"testing"
)

func TestAnnotateAllocation_ConservationAndUnknownPreservation(t *testing.T) {
	// 4 samples across a 2.0 GPU-hour window (each sample = 0.5 GPU-hours).
	states := []State{
		StateComputeBound,
		StateKVPinnedStandby,
		StateIdle,
		StateUnknown,
	}
	b := AnnotateAllocation(2.0, states)
	gotSum := b.Total()
	if math.Abs(gotSum-2.0) > 1e-9 {
		t.Fatalf("conservation violated: got sum %.12f, want 2.0", gotSum)
	}
	if b.ActiveHours != 0.5 || b.StandbyHours != 0.5 || b.IdleHours != 0.5 || b.UnknownHours != 0.5 {
		t.Fatalf("unexpected breakdown: %+v", b)
	}
}

func TestAnnotateAllocation_EmptyStatesStaysUnknown(t *testing.T) {
	// Matches #4615 waiting pod: GPUHours > 0 with zero DCGM samples must stay unknown, never idle.
	b := AnnotateAllocation(1.5, nil)
	if b.UnknownHours != 1.5 || b.IdleHours != 0 || b.ActiveHours != 0 || b.StandbyHours != 0 {
		t.Fatalf("expected all 1.5 GPUHours in UnknownHours, got %+v", b)
	}
}

func TestAnnotateAllocation_NonFiniteGPUHours(t *testing.T) {
	b := AnnotateAllocation(math.Inf(1), []State{StateIdle})
	if b.GPUHours != 0 || b.Total() != 0 {
		t.Fatalf("expected sanitized 0 for +Inf GPUHours, got %+v", b)
	}
}

func TestFormatPrometheusMetrics_BoundedLabelsAndDeterministicOrder(t *testing.T) {
	b := AnnotateAllocation(4.0, []State{StateComputeBound, StateVideoDecode, StateKVPinnedStandby, StateIdle})
	out := FormatPrometheusMetrics(AllocationLabels{
		Cluster:   "prod-1",
		Namespace: "ml",
		Pod:       "vllm-0",
		Container: "server",
	}, b)
	lines := strings.Split(strings.TrimSpace(out), "\n")
	if len(lines) != 4 {
		t.Fatalf("expected 4 exposition lines (active, standby, idle, unknown), got %d:\n%s", len(lines), out)
	}
	// ComputeBound + VideoDecode both count as ActiveHours (2.0).
	if !strings.Contains(lines[0], `state="active"`) || !strings.HasSuffix(lines[0], " 2") {
		t.Fatalf("unexpected active line: %q", lines[0])
	}
	// Ensure no high-cardinality raw reason/threshold labels leak in.
	for _, banned := range []string{"reason=", "threshold=", "error="} {
		if strings.Contains(out, banned) {
			t.Fatalf("unexpected high-cardinality label %q in:\n%s", banned, out)
		}
	}
}
