package main

import (
	"os"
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

func TestReplayCSV_DecoderColumn(t *testing.T) {
	csvData := strings.Join([]string{
		"# synthetic test fixture only",
		"timestamp,DCGM_FI_PROF_GR_ENGINE_ACTIVE,DCGM_FI_DEV_DEC_UTIL,DCGM_FI_DEV_DEC_UTIL_RATIO",
		"t0,0.02,50,",
		"t1,0.02,,0.50",
		"t2,0.02,0,",
		"t3,0.02,,",
	}, "\n")
	report, err := replayCSV(strings.NewReader(csvData), classifier.DefaultThresholds())
	if err != nil {
		t.Fatal(err)
	}
	if report.Counts[classifier.StateVideoDecode] != 2 || report.Counts[classifier.StateIdle] != 2 {
		t.Fatalf("unexpected counts: %+v", report.Counts)
	}
	if report.Completeness.Decoder != 3 || report.Completeness.GREngine != 4 {
		t.Fatalf("unexpected completeness: %+v", report.Completeness)
	}
	if report.Rows[0].Decoder != classifier.DecoderActive || report.Rows[2].Decoder != classifier.DecoderIdle || report.Rows[3].Decoder != classifier.DecoderUnknown {
		t.Fatalf("unexpected row decoder values: %+v", report.Rows)
	}
}

func TestReplayProm_DecoderFixture(t *testing.T) {
	f, err := os.Open("../../testdata/synthetic_decoder_scrape.prom")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	report, err := replayProm(f, classifier.DefaultThresholds())
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]classifier.State{
		"GPU-SYNTH-DEC-LEGACY": classifier.StateVideoDecode,
		"GPU-SYNTH-DEC-RATIO":  classifier.StateVideoDecode,
		"GPU-SYNTH-DEC-GAP":    classifier.StateUnknown,
		"GPU-SYNTH-NODEC":      classifier.StateIdle,
	}
	if report.TotalRows != len(want) {
		t.Fatalf("rows: %d", report.TotalRows)
	}
	for _, r := range report.Rows {
		if r.State != want[r.Timestamp] {
			t.Errorf("%s: got %s want %s (%s)", r.Timestamp, r.State, want[r.Timestamp], r.Reason)
		}
	}
	if report.Completeness.Decoder != 4 || report.Completeness.GREngine != 3 {
		t.Fatalf("unexpected completeness: %+v", report.Completeness)
	}
}
