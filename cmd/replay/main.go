package main

import (
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	classifier "github.com/satvikp-coder/opencost-gpu-state-poc"
)

type rowResult struct {
	Timestamp string           `json:"timestamp"`
	State     classifier.State `json:"state"`
	Reason    string           `json:"reason"`
}

type summaryReport struct {
	TotalRows            int                          `json:"totalRows"`
	Counts               map[classifier.State]int     `json:"counts"`
	Percentages          map[classifier.State]float64 `json:"percentages"`
	RawTransitions       int                          `json:"rawTransitions"`
	DebouncedTransitions int                          `json:"debouncedTransitions"`
	DebounceSamples      int                          `json:"debounceSamples"`
	Transitions          []string                     `json:"transitions"`
	Rows                 []rowResult                  `json:"rows"`
}

func parseOptionalFloat(s string) *float64 {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil
	}
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return nil
	}
	return &v
}

func replayCSV(r io.Reader, th classifier.Thresholds, debounce ...int) (summaryReport, error) {
	minStable := 1
	if len(debounce) > 0 && debounce[0] > 1 {
		minStable = debounce[0]
	}
	debouncer := classifier.NewDebouncer(minStable)
	cr := csv.NewReader(r)
	cr.Comment = '#'
	cr.FieldsPerRecord = -1

	header, err := cr.Read()
	if err != nil {
		return summaryReport{}, fmt.Errorf("read header: %w", err)
	}
	idx := make(map[string]int, len(header))
	for i, h := range header {
		idx[strings.TrimSpace(h)] = i
	}
	get := func(rec []string, col string) string {
		i, ok := idx[col]
		if !ok || i >= len(rec) {
			return ""
		}
		return rec[i]
	}

	report := summaryReport{
		Counts:          make(map[classifier.State]int),
		Percentages:     make(map[classifier.State]float64),
		DebounceSamples: minStable,
	}
	var prevRawState classifier.State
	var prevDebouncedState classifier.State
	for {
		rec, err := cr.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return summaryReport{}, fmt.Errorf("read row: %w", err)
		}
		raw := map[string]*float64{
			classifier.MetricGREngineUtilRatio:    parseOptionalFloat(get(rec, classifier.MetricGREngineUtilRatio)),
			classifier.MetricGREngineActiveLegacy: parseOptionalFloat(get(rec, classifier.MetricGREngineActiveLegacy)),
			classifier.MetricTensorUtilRatio:      parseOptionalFloat(get(rec, classifier.MetricTensorUtilRatio)),
			classifier.MetricDRAMUtilRatio:        parseOptionalFloat(get(rec, classifier.MetricDRAMUtilRatio)),
			classifier.MetricFBUsed:               parseOptionalFloat(get(rec, classifier.MetricFBUsed)),
			classifier.MetricFBFree:               parseOptionalFloat(get(rec, classifier.MetricFBFree)),
		}
		s := classifier.SampleFromMetricMap(raw)
		res := classifier.Classify(s, th)
		state := debouncer.Apply(res.State)
		ts := strings.TrimSpace(get(rec, "timestamp"))
		report.TotalRows++
		report.Counts[state]++
		report.Rows = append(report.Rows, rowResult{
			Timestamp: ts,
			State:     state,
			Reason:    res.Reason,
		})
		if prevRawState != "" && prevRawState != res.State {
			report.RawTransitions++
		}
		if prevDebouncedState != "" && prevDebouncedState != state {
			report.DebouncedTransitions++
			report.Transitions = append(report.Transitions, fmt.Sprintf("%s: %s -> %s", ts, prevDebouncedState, state))
		}
		prevRawState = res.State
		prevDebouncedState = state
	}

	if report.TotalRows > 0 {
		for st, cnt := range report.Counts {
			report.Percentages[st] = (float64(cnt) / float64(report.TotalRows)) * 100.0
		}
	}
	return report, nil
}

func replayProm(r io.Reader, th classifier.Thresholds) (summaryReport, error) {
	samples, err := classifier.ParsePromText(r)
	if err != nil {
		return summaryReport{}, fmt.Errorf("parse prom text: %w", err)
	}
	gpus := classifier.GroupPromSamplesByGPU(samples)
	report := summaryReport{
		Counts:      make(map[classifier.State]int),
		Percentages: make(map[classifier.State]float64),
	}
	for _, g := range gpus {
		res := classifier.Classify(g.Sample(), th)
		report.TotalRows++
		report.Counts[res.State]++
		report.Rows = append(report.Rows, rowResult{
			Timestamp: g.Key,
			State:     res.State,
			Reason:    res.Reason,
		})
	}
	if report.TotalRows > 0 {
		for st, cnt := range report.Counts {
			report.Percentages[st] = (float64(cnt) / float64(report.TotalRows)) * 100.0
		}
	}
	return report, nil
}

func main() {
	filePath := flag.String("file", "", "Path to GPU metric trace CSV or Prometheus text file")
	format := flag.String("format", "text", "Output format: text or json")
	promMode := flag.Bool("prom", false, "Parse input as Prometheus/OpenMetrics text exposition (auto-enabled for .prom files)")
	debounce := flag.Int("debounce", 1, "Minimum consecutive samples before switching valid states (CSV mode)")
	flag.Parse()

	if *filePath == "" {
		fmt.Fprintln(os.Stderr, "usage: replay -file <path.csv|path.prom> [-prom] [-debounce N] [-format text|json]")
		os.Exit(2)
	}
	f, err := os.Open(*filePath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "open %s: %v\n", *filePath, err)
		os.Exit(1)
	}
	defer f.Close()

	var report summaryReport
	useProm := *promMode || strings.HasSuffix(strings.ToLower(*filePath), ".prom")
	if useProm {
		report, err = replayProm(f, classifier.DefaultThresholds())
	} else {
		report, err = replayCSV(f, classifier.DefaultThresholds(), *debounce)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "replay error: %v\n", err)
		os.Exit(1)
	}

	if *format == "json" {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(report); err != nil {
			fmt.Fprintf(os.Stderr, "encode json: %v\n", err)
			os.Exit(1)
		}
		return
	}

	label := "rows"
	if useProm {
		label = "GPUs"
	}
	fmt.Printf("Total %s: %d\n", label, report.TotalRows)
	if !useProm {
		fmt.Printf("Transitions: raw=%d, debounced=%d (debounce=%d)\n", report.RawTransitions, report.DebouncedTransitions, report.DebounceSamples)
	}
	fmt.Println("State distribution:")
	for _, st := range []classifier.State{
		classifier.StateIdle,
		classifier.StateKVPinnedStandby,
		classifier.StateMemoryBoundDecode,
		classifier.StateComputeBound,
		classifier.StateUnknown,
	} {
		if cnt := report.Counts[st]; cnt > 0 {
			fmt.Printf("  %-22s %3d (%.1f%%)\n", st, cnt, report.Percentages[st])
		}
	}
	if useProm && len(report.Rows) > 0 {
		fmt.Println("Per-GPU:")
		for _, r := range report.Rows {
			fmt.Printf("  %-18s %-22s %s\n", r.Timestamp, r.State, r.Reason)
		}
	}
	if len(report.Transitions) > 0 {
		fmt.Println("Transitions:")
		for _, tr := range report.Transitions {
			fmt.Printf("  %s\n", tr)
		}
	}
}
