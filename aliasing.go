package classifier

import (
	"errors"
	"fmt"
	"math"
)

// SweepConfig describes one scrape schedule applied to a synthetic 1 Hz trace.
type SweepConfig struct {
	Interval  int     // scrape interval, seconds
	Window    int     // trailing window, seconds; 1 = point sample
	Debounce  int     // MinStableSamples
	Warmup    int     // first scrape is at index Warmup-1+offset
	Span      int     // Span/Interval scrapes per offset
	CutoffPct float64 // also used as DecoderActiveMin (CutoffPct/100)
}

// SweepResult summarises one sweep over every scrape offset in [0, Interval).
type SweepResult struct {
	Config      SweepConfig
	TruthPct    float64 // mean of the whole trace
	MinPct      float64 // lowest and highest per-offset mean
	MaxPct      float64
	MAEPct      float64 // mean |offset mean - truth|
	FalseAbove  int     // offsets at or above the cutoff while truth is below
	FalseBelow  int     // offsets below the cutoff while truth is at or above
	Transitions int     // debounced state changes, summed over all offsets
	WrongState  int     // offsets whose majority debounced state disagrees with truth
}

// SyntheticLockedTrace is a 660-sample 1 Hz trace, 95 if t%30 < 12 else 5
// (true mean 41). It is phase-locked to a 30 s scrape. Synthetic: not hardware data.
func SyntheticLockedTrace() []float64 {
	tr := make([]float64, 660)
	for t := range tr {
		if t%30 < 12 {
			tr[t] = 95
		} else {
			tr[t] = 5
		}
	}
	return tr
}

// SyntheticDipsTrace is a 700-sample 1 Hz trace, 5 if t%100 < 4 else 80
// (true mean 77). Synthetic: not hardware data.
func SyntheticDipsTrace() []float64 {
	tr := make([]float64, 700)
	for t := range tr {
		if t%100 < 4 {
			tr[t] = 5
		} else {
			tr[t] = 80
		}
	}
	return tr
}

// SweepOffsets scrapes trace at every offset in [0, Interval), classifies each
// reading through the real Classify (GR 0.02, VRAM 0.10, decoder = reading/100,
// default thresholds) and debounces per offset. It returns an error, never
// panics, for an invalid configuration.
func SweepOffsets(trace []float64, cfg SweepConfig) (SweepResult, error) {
	switch {
	case cfg.Interval <= 0 || cfg.Window <= 0 || cfg.Debounce <= 0 || cfg.Warmup <= 0 || cfg.Span <= 0:
		return SweepResult{}, errors.New("interval, window, debounce, warmup and span must be positive")
	case !(cfg.CutoffPct > 0) || math.IsInf(cfg.CutoffPct, 0):
		return SweepResult{}, errors.New("cutoff must be positive and finite")
	case cfg.Window > cfg.Warmup:
		return SweepResult{}, errors.New("window must not exceed warmup")
	case cfg.Span%cfg.Interval != 0:
		return SweepResult{}, errors.New("span must be a multiple of interval")
	}
	scrapes := cfg.Span / cfg.Interval
	last := cfg.Warmup - 1 + (cfg.Interval - 1) + cfg.Interval*(scrapes-1)
	if last >= len(trace) {
		return SweepResult{}, fmt.Errorf("last scrape index %d is outside the trace (len %d)", last, len(trace))
	}

	var truth float64
	for _, v := range trace {
		truth += v
	}
	truth /= float64(len(trace))
	truthAbove := truth >= cfg.CutoffPct

	th := DefaultThresholds()
	th.DecoderActiveMin = cfg.CutoffPct / 100

	res := SweepResult{Config: cfg, TruthPct: truth, MinPct: math.Inf(1), MaxPct: math.Inf(-1)}
	var absErr float64
	for k := 0; k < cfg.Interval; k++ {
		deb := NewDebouncer(cfg.Debounce)
		var sum float64
		var prev State
		decodeCount := 0
		for j := 0; j < scrapes; j++ {
			t := cfg.Warmup - 1 + k + cfg.Interval*j
			win := make([]*float64, 0, cfg.Window)
			for _, v := range trace[t-cfg.Window+1 : t+1] {
				v := v
				win = append(win, &v)
			}
			reading, _, ok := WindowMean(win, 1.0)
			if !ok {
				return SweepResult{}, fmt.Errorf("no reading at index %d", t)
			}
			sum += reading
			dec := reading / 100
			gr, vram := 0.02, 0.10
			state := deb.Apply(Classify(Sample{GREngineActive: &gr, VRAMUsedRatio: &vram, DecoderUtil: &dec}, th).State)
			if state == StateVideoDecode {
				decodeCount++
			}
			if prev != "" && state != prev {
				res.Transitions++
			}
			prev = state
		}
		mean := sum / float64(scrapes)
		res.MinPct = math.Min(res.MinPct, mean)
		res.MaxPct = math.Max(res.MaxPct, mean)
		absErr += math.Abs(mean - truth)
		above := mean >= cfg.CutoffPct
		if above && !truthAbove {
			res.FalseAbove++
		}
		if !above && truthAbove {
			res.FalseBelow++
		}
		if (decodeCount*2 > scrapes) != truthAbove {
			res.WrongState++
		}
	}
	res.MAEPct = absErr / float64(cfg.Interval)
	return res, nil
}
