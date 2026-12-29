package classifier

import (
	"math"
	"testing"
)

func TestWindowMean(t *testing.T) {
	t.Run("empty", func(t *testing.T) {
		if _, _, ok := WindowMean(nil, 0); ok {
			t.Fatal("empty slice must not be ok")
		}
	})
	t.Run("all missing with minCoverage 0", func(t *testing.T) {
		m, c, ok := WindowMean([]*float64{nil, nil}, 0)
		if ok || c != 0 {
			t.Fatalf("got %v %v %v", m, c, ok)
		}
	})
	t.Run("NaN and Inf ignored", func(t *testing.T) {
		m, c, ok := WindowMean([]*float64{fptr(1), fptr(math.NaN()), fptr(math.Inf(1)), fptr(math.Inf(-1)), fptr(3)}, 0.4)
		if !ok || m != 2 || math.Abs(c-0.4) > 1e-12 {
			t.Fatalf("got %v %v %v", m, c, ok)
		}
	})
	t.Run("coverage exactly at minimum", func(t *testing.T) {
		_, c, ok := WindowMean([]*float64{fptr(1), fptr(1), fptr(1), nil}, 0.75)
		if !ok || c != 0.75 {
			t.Fatalf("got %v %v", c, ok)
		}
	})
	t.Run("coverage just below minimum", func(t *testing.T) {
		_, c, ok := WindowMean([]*float64{fptr(1), fptr(1), nil, nil}, 0.75)
		if ok || c != 0.5 {
			t.Fatalf("got %v %v", c, ok)
		}
	})
}

func TestCheckCoverage_DropoutIsNotIdle(t *testing.T) {
	a := []*float64{fptr(.25), fptr(.25), fptr(.25), fptr(.25)}
	cases := []struct {
		name         string
		b            []*float64
		wantObserved int
		wantComplete bool
	}{
		{"dropout", []*float64{fptr(1), nil, nil, nil}, 1, false},
		{"real idle", []*float64{fptr(1), fptr(0), fptr(0), fptr(0)}, 4, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := CheckCoverage([]string{"A", "B"}, 4, map[string][]*float64{"A": a, "B": tc.b})
			if len(got) != 2 || got[0].Device != "A" || got[1].Device != "B" {
				t.Fatalf("got %+v", got)
			}
			if !got[0].Complete() || got[1].Observed != tc.wantObserved || got[1].Complete() != tc.wantComplete || got[1].Expected != 4 {
				t.Fatalf("got %+v", got)
			}
		})
	}
	t.Run("expected device absent", func(t *testing.T) {
		got := CheckCoverage([]string{"A", "B"}, 4, map[string][]*float64{"A": a})
		if len(got) != 2 || got[1].Device != "B" || got[1].Observed != 0 || got[1].Expected != 4 || got[1].Complete() {
			t.Fatalf("got %+v", got)
		}
	})
	t.Run("unexpected device reported, NaN not observed", func(t *testing.T) {
		got := CheckCoverage([]string{"B"}, 2, map[string][]*float64{"Z": {fptr(1), fptr(1)}, "B": {fptr(math.NaN()), fptr(1)}})
		if len(got) != 2 || got[0].Device != "B" || got[0].Observed != 1 || got[1].Device != "Z" {
			t.Fatalf("got %+v", got)
		}
	})
	t.Run("zero expected is never complete", func(t *testing.T) {
		if (DeviceCoverage{Device: "x", Observed: 5, Expected: 0}).Complete() {
			t.Fatal("Expected 0 must not be complete")
		}
	})
}
