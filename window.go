package classifier

import "sort"

// WindowMean averages the valid (non-nil, finite) samples. ok is false when the
// slice is empty, when no sample is valid (even if minCoverage is 0), or when
// valid/len(samples) < minCoverage. coverage is valid/len(samples).
func WindowMean(samples []*float64, minCoverage float64) (mean, coverage float64, ok bool) {
	if len(samples) == 0 {
		return 0, 0, false
	}
	var sum float64
	valid := 0
	for _, p := range samples {
		if v, good := SanitizeFloat(p); good {
			sum += v
			valid++
		}
	}
	coverage = float64(valid) / float64(len(samples))
	if valid == 0 || coverage < minCoverage {
		return 0, coverage, false
	}
	return sum / float64(valid), coverage, true
}

// DeviceCoverage compares how many samples a device delivered with how many
// were expected in the window.
type DeviceCoverage struct {
	Device   string
	Observed int
	Expected int // 0 for a device that was seen but not expected
}

// Complete reports whether the device delivered every expected sample.
func (c DeviceCoverage) Complete() bool { return c.Expected > 0 && c.Observed >= c.Expected }

// CheckCoverage reports every expected device plus any unexpected device seen,
// sorted by name. Only finite samples count as observed. An expected device with
// no series gets Observed 0; an unexpected device gets Expected 0 and so is
// never Complete. A device that never reported can only be found through the
// expected list.
func CheckCoverage(expected []string, samplesPerDevice int, series map[string][]*float64) []DeviceCoverage {
	byName := make(map[string]*DeviceCoverage)
	for _, d := range expected {
		byName[d] = &DeviceCoverage{Device: d, Expected: samplesPerDevice}
	}
	for d, s := range series {
		c, ok := byName[d]
		if !ok {
			c = &DeviceCoverage{Device: d}
			byName[d] = c
		}
		for _, p := range s {
			if _, good := SanitizeFloat(p); good {
				c.Observed++
			}
		}
	}
	out := make([]DeviceCoverage, 0, len(byName))
	for _, c := range byName {
		out = append(out, *c)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Device < out[j].Device })
	return out
}
