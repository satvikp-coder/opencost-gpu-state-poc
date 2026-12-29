package classifier

import (
	"math"
	"testing"
)

// All traces here are synthetic. Golden values come from an independent Python calculation.

func cfg(interval, window, debounce int) SweepConfig {
	return SweepConfig{Interval: interval, Window: window, Debounce: debounce, Warmup: 30, Span: 600, CutoffPct: 45}
}

func near(a, b, tol float64) bool { return math.Abs(a-b) <= tol }

func TestSyntheticTraces(t *testing.T) {
	l := SyntheticLockedTrace()
	if len(l) != 660 || l[0] != 95 || l[11] != 95 || l[12] != 5 || l[29] != 5 || l[30] != 95 {
		t.Fatalf("locked trace shape wrong (len %d)", len(l))
	}
	d := SyntheticDipsTrace()
	if len(d) != 700 || d[0] != 5 || d[3] != 5 || d[4] != 80 || d[99] != 80 || d[100] != 5 {
		t.Fatalf("dips trace shape wrong (len %d)", len(d))
	}
}

func TestSweepOffsets_Golden(t *testing.T) {
	type row struct {
		interval, window int
		min, max, mae    float64
		falseAbove       int
		trans            [2]int
		wrong            [2]int
	}
	locked := []row{
		{5, 1, 35, 50, 7.20, 2, [2]int{196, 196}, [2]int{0, 2}},
		{5, 5, 41, 41, 0, 0, [2]int{198, 198}, [2]int{0, 2}},
		{15, 1, 5, 50, 14.40, 12, [2]int{468, 0}, [2]int{0, 12}},
		{15, 15, 41, 41, 0, 0, [2]int{546, 0}, [2]int{0, 8}},
		{30, 1, 5, 95, 43.20, 12, [2]int{0, 0}, [2]int{12, 12}},
		{30, 10, 5, 95, 28.80, 13, [2]int{0, 0}, [2]int{13, 13}},
		{30, 30, 41, 41, 0, 0, [2]int{0, 0}, [2]int{0, 0}},
	}
	trace := SyntheticLockedTrace()
	for _, r := range locked {
		for i, n := range []int{1, 2} {
			res, err := SweepOffsets(trace, cfg(r.interval, r.window, n))
			if err != nil {
				t.Fatalf("locked %d/%d N=%d: %v", r.interval, r.window, n, err)
			}
			if !near(res.TruthPct, 41, 1e-9) || !near(res.MinPct, r.min, 0.005) || !near(res.MaxPct, r.max, 0.005) || !near(res.MAEPct, r.mae, 0.005) {
				t.Errorf("locked %d/%d N=%d stats: %+v", r.interval, r.window, n, res)
			}
			if res.FalseAbove != r.falseAbove || res.FalseBelow != 0 || res.Transitions != r.trans[i] || res.WrongState != r.wrong[i] {
				t.Errorf("locked %d/%d N=%d counts: %+v want fa=%d trans=%d wrong=%d", r.interval, r.window, n, res, r.falseAbove, r.trans[i], r.wrong[i])
			}
		}
	}

	dips := []struct {
		interval, window int
		min, max, mae    float64
		trans            [2]int
	}{
		{5, 1, 76.25, 80, 1.20, [2]int{48, 0}},
		{15, 1, 76.25, 80, 1.20, [2]int{48, 0}},
		{30, 1, 72.50, 80, 3.60, [2]int{44, 0}},
		{30, 10, 77, 77, 0, [2]int{0, 0}},
	}
	trace = SyntheticDipsTrace()
	for _, r := range dips {
		for i, n := range []int{1, 2} {
			res, err := SweepOffsets(trace, cfg(r.interval, r.window, n))
			if err != nil {
				t.Fatalf("dips %d/%d N=%d: %v", r.interval, r.window, n, err)
			}
			if !near(res.TruthPct, 77, 1e-9) || !near(res.MinPct, r.min, 0.005) || !near(res.MaxPct, r.max, 0.005) || !near(res.MAEPct, r.mae, 0.005) {
				t.Errorf("dips %d/%d N=%d stats: %+v", r.interval, r.window, n, res)
			}
			if res.FalseAbove != 0 || res.FalseBelow != 0 || res.WrongState != 0 || res.Transitions != r.trans[i] {
				t.Errorf("dips %d/%d N=%d counts: %+v want trans=%d", r.interval, r.window, n, res, r.trans[i])
			}
		}
	}
}

func TestSweepOffsets_ShortWindowCanAddDisagreements(t *testing.T) {
	trace := SyntheticLockedTrace()
	w1, err1 := SweepOffsets(trace, cfg(30, 1, 1))
	w10, err2 := SweepOffsets(trace, cfg(30, 10, 1))
	if err1 != nil || err2 != nil {
		t.Fatal(err1, err2)
	}
	if !(w10.MAEPct < w1.MAEPct) {
		t.Fatalf("w=10 MAE %.2f should be below w=1 MAE %.2f", w10.MAEPct, w1.MAEPct)
	}
	if !(w10.FalseAbove > w1.FalseAbove) {
		t.Fatalf("w=10 FalseAbove %d should exceed w=1 FalseAbove %d", w10.FalseAbove, w1.FalseAbove)
	}
}

func TestSweepOffsets_HysteresisDoesNotFixPhaseLock(t *testing.T) {
	res, err := SweepOffsets(SyntheticLockedTrace(), cfg(15, 1, 2))
	if err != nil {
		t.Fatal(err)
	}
	if res.Transitions != 0 || res.WrongState != 12 {
		t.Fatalf("N=2 should give a quiet but wrong timeline, got %+v", res)
	}
}

func TestSweepOffsets_InvalidConfig(t *testing.T) {
	trace := SyntheticLockedTrace()
	good := cfg(15, 1, 1)
	mut := func(f func(*SweepConfig)) SweepConfig { c := good; f(&c); return c }
	cases := map[string]SweepConfig{
		"zero interval": mut(func(c *SweepConfig) { c.Interval = 0 }),
		"zero window":   mut(func(c *SweepConfig) { c.Window = 0 }),
		"zero debounce": mut(func(c *SweepConfig) { c.Debounce = 0 }),
		"zero warmup":   mut(func(c *SweepConfig) { c.Warmup = 0 }),
		"zero span":     mut(func(c *SweepConfig) { c.Span = 0 }),
		"zero cutoff":   mut(func(c *SweepConfig) { c.CutoffPct = 0 }),
		"negative":      mut(func(c *SweepConfig) { c.Interval = -5 }),
		"window>warmup": mut(func(c *SweepConfig) { c.Window = 31 }),
		"span%interval": mut(func(c *SweepConfig) { c.Span = 601 }),
		"past trace":    mut(func(c *SweepConfig) { c.Span = 900 }),
	}
	for name, c := range cases {
		if _, err := SweepOffsets(trace, c); err == nil {
			t.Errorf("%s: expected error", name)
		}
	}
	if _, err := SweepOffsets(nil, good); err == nil {
		t.Error("nil trace: expected error")
	}
}
