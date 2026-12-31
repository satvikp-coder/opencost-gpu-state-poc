package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	classifier "github.com/satvikp-coder/opencost-gpu-state-poc"
)

func TestReplayV07SimplifiedCSVAndWaitingPodUnknown(t *testing.T) {
	p := filepath.Join("..", "..", "testdata", "replay", "l4_2xt4_synthetic.csv")
	f, err := os.Open(p)
	if err != nil {
		t.Fatalf("open fixture: %v", err)
	}
	defer f.Close()

	rep, err := replayCSVOpts(f, classifier.DefaultThresholds(), replayOptions{Window: 1, CompareBaseline: true, StrictInput: true})
	if err != nil {
		t.Fatalf("replayCSVOpts: %v", err)
	}
	if rep.TotalRows != 12 {
		t.Fatalf("total rows = %d, want 12", rep.TotalRows)
	}
	// Row 0 is scheduled waiting pod with no GR_ENGINE -> MUST stay unknown (#4615/#4498).
	if rep.Rows[0].State != classifier.StateUnknown || rep.Rows[0].Diagnostic != "waiting_pod_no_dcgm" {
		t.Fatalf("waiting pod row = %+v, want unknown with waiting_pod_no_dcgm", rep.Rows[0])
	}
	if rep.Counts[classifier.StateComputeBound] == 0 {
		t.Fatalf("expected compute_bound rows in fixture, got %+v", rep.Counts)
	}
	if rep.BaselineCounts["unknown(#4498)"] < 1 {
		t.Fatalf("expected baseline unknown(#4498) >= 1, got %+v", rep.BaselineCounts)
	}
}

func TestReplayV07StrictInputRejectsMissingGRColumn(t *testing.T) {
	src := "timestamp,gpu_id,power_w\n2026-12-30T00:00:00Z,gpu-0,25.0\n"
	_, err := replayCSVOpts(strings.NewReader(src), classifier.DefaultThresholds(), replayOptions{StrictInput: true})
	if err == nil || !strings.Contains(err.Error(), "strict-input") {
		t.Fatalf("expected strict-input error, got %v", err)
	}
}

func TestReplayV07SamplePromFixture(t *testing.T) {
	p := filepath.Join("..", "..", "testdata", "replay", "sample_dcgm.prom")
	f, err := os.Open(p)
	if err != nil {
		t.Fatalf("open prom fixture: %v", err)
	}
	defer f.Close()

	rep, err := replayProm(f, classifier.DefaultThresholds())
	if err != nil {
		t.Fatalf("replayProm: %v", err)
	}
	if rep.TotalRows != 4 {
		t.Fatalf("total GPUs = %d, want 4", rep.TotalRows)
	}
	if rep.Counts[classifier.StateComputeBound] != 1 || rep.Counts[classifier.StateKVPinnedStandby] != 1 || rep.Counts[classifier.StateUnknown] != 2 {
		t.Fatalf("unexpected prom counts: %+v", rep.Counts)
	}
	foundWaiting := false
	for _, r := range rep.Rows {
		if r.Diagnostic == "waiting_pod_no_dcgm" {
			foundWaiting = true
		}
	}
	if !foundWaiting {
		t.Fatalf("expected waiting_pod_no_dcgm diagnostic in prom fixture rows: %+v", rep.Rows)
	}
}
