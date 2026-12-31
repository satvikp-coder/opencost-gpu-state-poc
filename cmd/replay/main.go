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
	Timestamp  string                   `json:"timestamp"`
	State      classifier.State         `json:"state"`
	Reason     string                   `json:"reason"`
	Decoder    classifier.DecoderStatus `json:"decoder"`
	Baseline   string                   `json:"baseline,omitempty"`
	GPUID      string                   `json:"gpuId,omitempty"`
	Diagnostic string                   `json:"diagnostic,omitempty"`
}

type metricCompleteness struct {
	GREngine int `json:"GR_ENGINE"`
	Tensor   int `json:"TENSOR"`
	DRAM     int `json:"DRAM"`
	FBUsed   int `json:"FB_USED"`
	FBFree   int `json:"FB_FREE"`
	Decoder  int `json:"DEC"`
}

type summaryReport struct {
	TotalRows            int                          `json:"totalRows"`
	Counts               map[classifier.State]int     `json:"counts"`
	Percentages          map[classifier.State]float64 `json:"percentages"`
	Completeness         metricCompleteness           `json:"completeness"`
	UnknownReasons       map[string]int               `json:"unknownReasons,omitempty"`
	RawTransitions       int                          `json:"rawTransitions"`
	DebouncedTransitions int                          `json:"debouncedTransitions"`
	DebounceSamples      int                          `json:"debounceSamples"`
	WindowSamples        int                          `json:"windowSamples,omitempty"`
	BaselineCounts       map[string]int               `json:"baselineCounts,omitempty"`
	Transitions          []string                     `json:"transitions"`
	Rows                 []rowResult                  `json:"rows"`
}

// normalizeRowMap maps simplified v0.7 CSV column names (gr_engine_active,
// tensor_active, vram_used_pct, etc.) into the DCGM metric map understood by
// classifier.SampleFromMetricMap without inventing missing profiling counters.
func normalizeRowMap(raw map[string]*float64) {
	if _, ok := raw[classifier.MetricGREngineActiveLegacy]; !ok {
		if v, exists := raw["gr_engine_active"]; exists && v != nil {
			raw[classifier.MetricGREngineActiveLegacy] = v
		}
	}
	if _, ok := raw[classifier.MetricTensorActiveLegacy]; !ok {
		if v, exists := raw["tensor_active"]; exists && v != nil {
			raw[classifier.MetricTensorActiveLegacy] = v
		}
	}
	if _, ok := raw[classifier.MetricDRAMActiveLegacy]; !ok {
		if v, exists := raw["dram_active"]; exists && v != nil {
			raw[classifier.MetricDRAMActiveLegacy] = v
		}
	}
	if _, ok := raw[classifier.MetricFBUsed]; !ok {
		if v, exists := classifier.SanitizeFloat(raw["vram_used_pct"]); exists && v >= 0 && v <= 100 {
			used := v
			free := 100.0 - v
			raw[classifier.MetricFBUsed] = &used
			raw[classifier.MetricFBFree] = &free
		}
	}
}

func baselineClassify(s classifier.Sample, th classifier.Thresholds) string {
	gr, ok := classifier.SanitizeFloat(s.GREngineActive)
	if !ok {
		return "unknown(#4498)"
	}
	if gr >= th.ActiveGRMin {
		return "busy"
	}
	return "idle"
}

func isWaitingPod(raw map[string]*float64) bool {
	sched, hasSched := classifier.SanitizeFloat(raw["scheduled_not_terminated"])
	run, hasRun := classifier.SanitizeFloat(raw["running_containers"])
	return hasSched && sched > 0 && (!hasRun || run == 0)
}

func isStrictValidHeader(idx map[string]int) bool {
	keys := []string{
		classifier.MetricGREngineActiveLegacy,
		classifier.MetricGREngineUtilRatio,
		"gr_engine_active",
	}
	for _, k := range keys {
		if _, ok := idx[k]; ok {
			return true
		}
	}
	return false
}

func recordCompleteness(c *metricCompleteness, raw map[string]*float64) {
	if _, _, ok := classifier.ResolveGREngine(raw); ok {
		c.GREngine++
	}
	if _, _, ok := classifier.ResolveTensor(raw); ok {
		c.Tensor++
	}
	if _, _, ok := classifier.ResolveDRAM(raw); ok {
		c.DRAM++
	}
	if _, _, ok := firstFinite(raw, classifier.MetricFBUsedBytes, classifier.MetricFBUsed); ok {
		c.FBUsed++
	}
	if _, _, ok := firstFinite(raw, classifier.MetricFBFreeBytes, classifier.MetricFBFree); ok {
		c.FBFree++
	}
	if _, _, ok := classifier.ResolveDecoderUtil(raw); ok {
		c.Decoder++
	}
}

// firstFinite reports the first of names that holds a finite value.
func firstFinite(raw map[string]*float64, names ...string) (float64, string, bool) {
	for _, n := range names {
		if v, ok := classifier.SanitizeFloat(raw[n]); ok {
			return v, n, true
		}
	}
	return 0, "", false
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
	return replayCSVOpts(r, th, replayOptions{Debounce: firstIntOr(debounce, 1), Window: 1})
}

type replayOptions struct {
	Debounce        int
	Window          int
	CompareBaseline bool
	StrictInput     bool
}

func firstIntOr(vals []int, fallback int) int {
	if len(vals) > 0 && vals[0] > 1 {
		return vals[0]
	}
	return fallback
}

func replayCSVOpts(r io.Reader, th classifier.Thresholds, opts replayOptions) (summaryReport, error) {
	minStable := opts.Debounce
	if minStable < 1 {
		minStable = 1
	}
	if opts.Window > 1 && minStable == 1 {
		minStable = opts.Window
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
	if opts.StrictInput && !isStrictValidHeader(idx) {
		return summaryReport{}, fmt.Errorf("strict-input: missing required GR engine column (DCGM_FI_PROF_GR_ENGINE_ACTIVE, DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO, or gr_engine_active)")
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
		UnknownReasons:  make(map[string]int),
		BaselineCounts:  make(map[string]int),
		DebounceSamples: minStable,
		WindowSamples:   opts.Window,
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
		raw := make(map[string]*float64, len(header))
		for name, i := range idx {
			if name == "timestamp" || name == "gpu_id" || name == "model" || name == "" || i >= len(rec) {
				continue
			}
			raw[name] = parseOptionalFloat(rec[i])
		}
		normalizeRowMap(raw)
		recordCompleteness(&report.Completeness, raw)
		s := classifier.SampleFromMetricMap(raw)
		res := classifier.Classify(s, th)
		diag := ""
		if res.State == classifier.StateUnknown && isWaitingPod(raw) {
			res.Reason = "waiting scheduled pod with no DCGM samples (#4615/#4498)"
			diag = "waiting_pod_no_dcgm"
		}
		state := debouncer.Apply(res.State)
		base := baselineClassify(s, th)
		report.BaselineCounts[base]++
		if state == classifier.StateUnknown {
			report.UnknownReasons[res.Reason]++
		}
		ts := strings.TrimSpace(get(rec, "timestamp"))
		report.TotalRows++
		report.Counts[state]++
		report.Rows = append(report.Rows, rowResult{
			Timestamp:  ts,
			GPUID:      strings.TrimSpace(get(rec, "gpu_id")),
			State:      state,
			Reason:     res.Reason,
			Decoder:    res.Decoder,
			Baseline:   base,
			Diagnostic: diag,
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
		Counts:         make(map[classifier.State]int),
		Percentages:    make(map[classifier.State]float64),
		UnknownReasons: make(map[string]int),
		BaselineCounts: make(map[string]int),
	}
	for _, g := range gpus {
		recordCompleteness(&report.Completeness, g.Raw)
		s := g.Sample()
		res := classifier.Classify(s, th)
		diag := ""
		if res.State == classifier.StateUnknown {
			if v, ok := classifier.SanitizeFloat(g.Raw["pod_resources_reserved"]); ok && v > 0 {
				res.Reason = "waiting scheduled pod with no DCGM samples (#4615/#4498)"
				diag = "waiting_pod_no_dcgm"
			}
			report.UnknownReasons[res.Reason]++
		}
		base := baselineClassify(s, th)
		report.BaselineCounts[base]++
		report.TotalRows++
		report.Counts[res.State]++
		report.Rows = append(report.Rows, rowResult{
			Timestamp:  g.Key,
			GPUID:      g.Key,
			State:      res.State,
			Reason:     res.Reason,
			Decoder:    res.Decoder,
			Baseline:   base,
			Diagnostic: diag,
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
	inputPath := flag.String("input", "", "Alias for -file (path to .csv or .prom input)")
	format := flag.String("format", "text", "Output format: text, markdown, or json")
	promMode := flag.Bool("prom", false, "Parse input as Prometheus/OpenMetrics text exposition (auto-enabled for .prom files)")
	debounce := flag.Int("debounce", 1, "Minimum consecutive samples before switching valid states (CSV mode)")
	window := flag.Int("window", 1, "Window/debounce size for CSV replay (e.g. 1 or 10)")
	compareBaseline := flag.Bool("compare-baseline", false, "Print baseline busy/idle vs 4-state comparison summary")
	strictInput := flag.Bool("strict-input", false, "Fail on CSV inputs missing required GR engine column")
	flag.Parse()

	path := *filePath
	if path == "" {
		path = *inputPath
	}
	if path == "" {
		fmt.Fprintln(os.Stderr, "usage: replay --input <path.csv|path.prom> [-prom] [-debounce N] [--window 1|10] [--compare-baseline] [--strict-input] [--format text|markdown|json]")
		os.Exit(2)
	}
	f, err := os.Open(path)
	if err != nil {
		fmt.Fprintf(os.Stderr, "open %s: %v\n", path, err)
		os.Exit(1)
	}
	defer f.Close()

	var report summaryReport
	useProm := *promMode || strings.HasSuffix(strings.ToLower(path), ".prom")
	if useProm {
		report, err = replayProm(f, classifier.DefaultThresholds())
	} else {
		report, err = replayCSVOpts(f, classifier.DefaultThresholds(), replayOptions{
			Debounce:        *debounce,
			Window:          *window,
			CompareBaseline: *compareBaseline,
			StrictInput:     *strictInput,
		})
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

	if *format == "markdown" {
		fmt.Printf("| Timestamp / GPU | State (v0.7) | Baseline (`GR>=0.10`) | Reason |\n")
		fmt.Printf("| :--- | :--- | :--- | :--- |\n")
		for _, r := range report.Rows {
			id := r.Timestamp
			if !useProm && r.GPUID != "" {
				id = fmt.Sprintf("%s (`%s`)", r.Timestamp, r.GPUID)
			}
			fmt.Printf("| %s | `%s` | `%s` | %s |\n", id, r.State, r.Baseline, r.Reason)
		}
		if *compareBaseline {
			fmt.Printf("\n**Baseline counts:** ")
			for _, k := range []string{"busy", "idle", "unknown(#4498)"} {
				if c := report.BaselineCounts[k]; c > 0 {
					fmt.Printf("`%s=%d` ", k, c)
				}
			}
			fmt.Println()
		}
		return
	}

	label := "rows"
	if useProm {
		label = "GPUs"
	}
	fmt.Printf("Total %s: %d\n", label, report.TotalRows)
	fmt.Printf("Completeness: GR_ENGINE=%d/%d TENSOR=%d/%d DRAM=%d/%d FB_USED=%d/%d FB_FREE=%d/%d DEC=%d/%d\n",
		report.Completeness.GREngine, report.TotalRows,
		report.Completeness.Tensor, report.TotalRows,
		report.Completeness.DRAM, report.TotalRows,
		report.Completeness.FBUsed, report.TotalRows,
		report.Completeness.FBFree, report.TotalRows,
		report.Completeness.Decoder, report.TotalRows)
	if !useProm {
		fmt.Printf("Transitions: raw=%d, debounced=%d (debounce=%d)\n", report.RawTransitions, report.DebouncedTransitions, report.DebounceSamples)
	}
	fmt.Println("State distribution:")
	for _, st := range []classifier.State{
		classifier.StateIdle,
		classifier.StateKVPinnedStandby,
		classifier.StateMemoryBoundDecode,
		classifier.StateComputeBound,
		classifier.StateVideoDecode,
		classifier.StateUnknown,
	} {
		if cnt := report.Counts[st]; cnt > 0 {
			fmt.Printf("  %-22s %3d (%.1f%%)\n", st, cnt, report.Percentages[st])
		}
	}
	if len(report.UnknownReasons) > 0 {
		fmt.Println("Unknown reasons:")
		for reason, cnt := range report.UnknownReasons {
			fmt.Printf("  %3d  %s\n", cnt, reason)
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
