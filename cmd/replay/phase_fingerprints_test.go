package main

import (
	"bytes"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	classifier "github.com/satvikp-coder/opencost-gpu-state-poc"
)

func TestReplayCSV_PhaseFingerprintsV05Behavior(t *testing.T) {
	const provenanceTag = "synthetic_from_ishwar170695_report"

	cases := []struct {
		name                 string
		file                 string
		debounce             int
		wantTotalRows        int
		wantCounts           map[classifier.State]int
		wantCompleteness     metricCompleteness
		wantRawTransitions   int
		wantDebTransitions   int
		wantTransitions      []string
		wantUnknownReasons   map[string]int
		checkAllDecoderUnset bool
	}{
		{
			name:                 "h2d_weight_load_debounce1",
			file:                 "h2d_weight_load_synthetic.csv",
			debounce:             1,
			wantTotalRows:        6,
			wantCounts:           map[classifier.State]int{classifier.StateIdle: 6},
			wantCompleteness:     metricCompleteness{GREngine: 6, FBUsed: 6, FBFree: 6},
			wantRawTransitions:   0,
			wantDebTransitions:   0,
			checkAllDecoderUnset: true,
		},
		{
			name:                 "h2d_weight_load_debounce2",
			file:                 "h2d_weight_load_synthetic.csv",
			debounce:             2,
			wantTotalRows:        6,
			wantCounts:           map[classifier.State]int{classifier.StateIdle: 6},
			wantCompleteness:     metricCompleteness{GREngine: 6, FBUsed: 6, FBFree: 6},
			wantRawTransitions:   0,
			wantDebTransitions:   0,
			checkAllDecoderUnset: true,
		},
		{
			name:                 "cuda_graph_capture_debounce1",
			file:                 "cuda_graph_capture_synthetic.csv",
			debounce:             1,
			wantTotalRows:        10,
			wantCounts:           map[classifier.State]int{classifier.StateComputeBound: 10},
			wantCompleteness:     metricCompleteness{GREngine: 10, Tensor: 10},
			wantRawTransitions:   0,
			wantDebTransitions:   0,
			checkAllDecoderUnset: true,
		},
		{
			name:                 "cuda_graph_capture_debounce2",
			file:                 "cuda_graph_capture_synthetic.csv",
			debounce:             2,
			wantTotalRows:        10,
			wantCounts:           map[classifier.State]int{classifier.StateComputeBound: 10},
			wantCompleteness:     metricCompleteness{GREngine: 10, Tensor: 10},
			wantRawTransitions:   0,
			wantDebTransitions:   0,
			checkAllDecoderUnset: true,
		},
		{
			name:               "warm_kv_standby_debounce1",
			file:               "warm_kv_standby_synthetic.csv",
			debounce:           1,
			wantTotalRows:      6,
			wantCounts:         map[classifier.State]int{classifier.StateIdle: 1, classifier.StateKVPinnedStandby: 5},
			wantCompleteness:   metricCompleteness{GREngine: 6, FBUsed: 6, FBFree: 6},
			wantRawTransitions: 1,
			wantDebTransitions: 1,
			wantTransitions:    []string{"t1: idle -> kv_pinned_standby"},
		},
		{
			name:               "warm_kv_standby_debounce2",
			file:               "warm_kv_standby_synthetic.csv",
			debounce:           2,
			wantTotalRows:      6,
			wantCounts:         map[classifier.State]int{classifier.StateIdle: 2, classifier.StateKVPinnedStandby: 4},
			wantCompleteness:   metricCompleteness{GREngine: 6, FBUsed: 6, FBFree: 6},
			wantRawTransitions: 1,
			wantDebTransitions: 1,
			wantTransitions:    []string{"t2: idle -> kv_pinned_standby"},
		},
		{
			name:               "nccl_spin_wait_asymmetric_debounce1",
			file:               "nccl_spin_wait_asymmetric_synthetic.csv",
			debounce:           1,
			wantTotalRows:      4,
			wantCounts:         map[classifier.State]int{classifier.StateUnknown: 4},
			wantCompleteness:   metricCompleteness{},
			wantRawTransitions: 0,
			wantDebTransitions: 0,
			wantUnknownReasons: map[string]int{
				"missing or non-finite GR_ENGINE metric (gpuUsageAvailable=false)": 4,
			},
		},
		{
			name:               "nccl_spin_wait_asymmetric_debounce2",
			file:               "nccl_spin_wait_asymmetric_synthetic.csv",
			debounce:           2,
			wantTotalRows:      4,
			wantCounts:         map[classifier.State]int{classifier.StateUnknown: 4},
			wantCompleteness:   metricCompleteness{},
			wantRawTransitions: 0,
			wantDebTransitions: 0,
			wantUnknownReasons: map[string]int{
				"missing or non-finite GR_ENGINE metric (gpuUsageAvailable=false)": 4,
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join("..", "..", "testdata", "phase_fingerprints", tc.file)
			rawBytes, err := os.ReadFile(path)
			if err != nil {
				t.Fatalf("read %s: %v", path, err)
			}
			if !bytes.Contains(rawBytes, []byte(provenanceTag)) {
				t.Fatalf("%s missing provenance tag %q", path, provenanceTag)
			}

			report, err := replayCSV(bytes.NewReader(rawBytes), classifier.DefaultThresholds(), tc.debounce)
			if err != nil {
				t.Fatalf("replayCSV(%s, debounce=%d): %v", tc.file, tc.debounce, err)
			}
			if report.TotalRows != tc.wantTotalRows {
				t.Fatalf("TotalRows: got %d, want %d", report.TotalRows, tc.wantTotalRows)
			}
			if !reflect.DeepEqual(report.Counts, tc.wantCounts) {
				t.Fatalf("Counts: got %+v, want %+v", report.Counts, tc.wantCounts)
			}
			if report.Completeness != tc.wantCompleteness {
				t.Fatalf("Completeness: got %+v, want %+v", report.Completeness, tc.wantCompleteness)
			}
			if report.RawTransitions != tc.wantRawTransitions {
				t.Fatalf("RawTransitions: got %d, want %d", report.RawTransitions, tc.wantRawTransitions)
			}
			if report.DebouncedTransitions != tc.wantDebTransitions {
				t.Fatalf("DebouncedTransitions: got %d, want %d", report.DebouncedTransitions, tc.wantDebTransitions)
			}
			if !reflect.DeepEqual(report.Transitions, tc.wantTransitions) {
				t.Fatalf("Transitions: got %v, want %v", report.Transitions, tc.wantTransitions)
			}
			if tc.wantUnknownReasons != nil && !reflect.DeepEqual(report.UnknownReasons, tc.wantUnknownReasons) {
				t.Fatalf("UnknownReasons: got %+v, want %+v", report.UnknownReasons, tc.wantUnknownReasons)
			}
			if tc.checkAllDecoderUnset {
				for i, row := range report.Rows {
					if row.Decoder != classifier.DecoderUnknown {
						t.Fatalf("row[%d].Decoder: got %s, want %s", i, row.Decoder, classifier.DecoderUnknown)
					}
				}
			}
		})
	}
}

func TestClassify_NCCLCounterfactualStaysUnknown(t *testing.T) {
	gr := 1.00
	zero := 0.0
	th := classifier.DefaultThresholds()
	const wantReason = "GR_ENGINE 1.00 >= 0.10 but optional TENSOR/DRAM counters missing or below thresholds"

	cases := []struct {
		name   string
		sample classifier.Sample
	}{
		{
			name: "naive_gpu_util_shim_with_zero_tensor_dram",
			sample: classifier.Sample{
				GREngineActive: &gr,
				TensorActive:   &zero,
				DRAMActive:     &zero,
			},
		},
		{
			name: "naive_gpu_util_shim_without_optional_counters",
			sample: classifier.Sample{
				GREngineActive: &gr,
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := classifier.Classify(tc.sample, th)
			if res.State != classifier.StateUnknown {
				t.Fatalf("State: got %s, want %s (reason=%q)", res.State, classifier.StateUnknown, res.Reason)
			}
			if res.Reason != wantReason {
				t.Fatalf("Reason: got %q, want %q", res.Reason, wantReason)
			}
		})
	}
}
