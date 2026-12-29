// Command aliasbench prints scrape-offset sweeps over two SYNTHETIC 1 Hz traces.
// Nothing here is a hardware measurement and no cutoff is calibrated.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"

	classifier "github.com/satvikp-coder/opencost-gpu-state-poc"
)

const banner = "All data below is synthetic (generated traces, not hardware measurements); the 45% cutoff is illustrative, not calibrated."

type traceReport struct {
	Trace   string                   `json:"trace"`
	Results []classifier.SweepResult `json:"results"`
}

func windows(interval int) []int {
	out := []int{1}
	for _, w := range []int{10, interval} {
		dup := false
		for _, e := range out {
			dup = dup || e == w
		}
		if !dup {
			out = append(out, w)
		}
	}
	return out
}

func sweepAll(name string, trace []float64) (traceReport, error) {
	rep := traceReport{Trace: name}
	for _, interval := range []int{5, 15, 30} {
		for _, w := range windows(interval) {
			for _, n := range []int{1, 2} {
				res, err := classifier.SweepOffsets(trace, classifier.SweepConfig{
					Interval: interval, Window: w, Debounce: n, Warmup: 30, Span: 600, CutoffPct: 45,
				})
				if err != nil {
					return rep, fmt.Errorf("%s interval=%d window=%d N=%d: %w", name, interval, w, n, err)
				}
				rep.Results = append(rep.Results, res)
			}
		}
	}
	return rep, nil
}

func run(w io.Writer, format string) error {
	locked, err := sweepAll("locked", classifier.SyntheticLockedTrace())
	if err != nil {
		return err
	}
	dips, err := sweepAll("dips", classifier.SyntheticDipsTrace())
	if err != nil {
		return err
	}
	reports := []traceReport{locked, dips}
	switch format {
	case "json":
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		return enc.Encode(struct {
			Note    string        `json:"note"`
			Reports []traceReport `json:"reports"`
		}{banner, reports})
	case "text":
		fmt.Fprintln(w, banner)
		for _, r := range reports {
			fmt.Fprintf(w, "\n### %s trace (truth %.2f%%)\n\n", r.Trace, r.Results[0].TruthPct)
			fmt.Fprintln(w, "| Interval | Window | N | Min-Max % | MAE pp | FalseAbove | FalseBelow | Transitions | WrongState |")
			fmt.Fprintln(w, "|---:|---:|---:|---|---:|---:|---:|---:|---:|")
			for _, s := range r.Results {
				fmt.Fprintf(w, "| %d | %d | %d | %.2f-%.2f | %.2f | %d | %d | %d | %d |\n",
					s.Config.Interval, s.Config.Window, s.Config.Debounce, s.MinPct, s.MaxPct, s.MAEPct,
					s.FalseAbove, s.FalseBelow, s.Transitions, s.WrongState)
			}
		}
		return nil
	}
	return fmt.Errorf("unknown format %q (want text or json)", format)
}

func main() {
	format := flag.String("format", "text", "Output format: text or json")
	flag.Parse()
	if err := run(os.Stdout, *format); err != nil {
		fmt.Fprintf(os.Stderr, "aliasbench: %v\n", err)
		os.Exit(1)
	}
}
