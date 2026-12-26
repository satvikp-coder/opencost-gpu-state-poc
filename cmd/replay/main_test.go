package main

import (
	"strings"
	"testing"

	classifier "github.com/satvikp-coder/opencost-gpu-state-poc"
)

func TestReplayCSV_SyntheticAndEdgeCases(t *testing.T) {
	csvData := strings.Join([]string{
		"# synthetic test fixture only",
		"timestamp,DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO,DCGM_FI_PROF_PIPE_TENSOR_UTIL_RATIO,DCGM_FI_PROF_DRAM_UTIL_RATIO,DCGM_FI_DEV_FB_USED,DCGM_FI_DEV_FB_FREE",
		"t0,0.00,0.00,0.00,1000,19000",
		"t1,0.00,0.00,0.00,15000,5000",
		"t2,0.92,0.00,0.85,15000,5000",
		"t3,0.98,0.20,0.75,15000,5000",
		"t4,NaN,0.00,0.00,15000,5000",
		"t5,+Inf,0.00,0.00,15000,5000",
		"t6,,,,,",
	}, "\n")

	report, err := replayCSV(strings.NewReader(csvData), classifier.DefaultThresholds())
	if err != nil {
		t.Fatalf("replayCSV failed: %v", err)
	}
	if report.TotalRows != 7 {
		t.Fatalf("expected 7 rows, got %d", report.TotalRows)
	}
	if report.Counts[classifier.StateIdle] != 1 {
		t.Fatalf("expected 1 idle, got %d", report.Counts[classifier.StateIdle])
	}
	if report.Counts[classifier.StateKVPinnedStandby] != 1 {
		t.Fatalf("expected 1 kv_pinned_standby, got %d", report.Counts[classifier.StateKVPinnedStandby])
	}
	if report.Counts[classifier.StateMemoryBoundDecode] != 1 {
		t.Fatalf("expected 1 memory_bound_decode, got %d", report.Counts[classifier.StateMemoryBoundDecode])
	}
	if report.Counts[classifier.StateComputeBound] != 1 {
		t.Fatalf("expected 1 compute_bound, got %d", report.Counts[classifier.StateComputeBound])
	}
	if report.Counts[classifier.StateUnknown] != 3 {
		t.Fatalf("expected 3 unknown (NaN/+Inf/blank), got %d", report.Counts[classifier.StateUnknown])
	}
	if len(report.Transitions) != 4 {
		t.Fatalf("expected 4 transitions, got %v", report.Transitions)
	}
	if report.Completeness.GREngine != 4 || report.Completeness.Tensor != 6 || report.Completeness.DRAM != 6 || report.Completeness.FBUsed != 6 || report.Completeness.FBFree != 6 {
		t.Fatalf("unexpected completeness: %+v", report.Completeness)
	}
	if len(report.UnknownReasons) != 1 {
		t.Fatalf("expected 1 distinct unknown reason, got %+v", report.UnknownReasons)
	}
}
