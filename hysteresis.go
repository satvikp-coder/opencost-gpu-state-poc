package classifier

// Hysteresis debounces transient single-sample state spikes.
//
// Policy for StateUnknown (missing or non-finite telemetry):
//   - StateUnknown is emitted immediately and clears any pending transition streak,
//     so missing data is never masked as a valid GPU state.
//
// When MinStableSamples <= 1, Debouncer acts as a direct pass-through (preserving
// default v0.1/v0.2 behavior).
type Debouncer struct {
	MinStableSamples int

	active       State
	pending      State
	pendingCount int
}

// NewDebouncer returns a Debouncer requiring minStable consecutive matching
// samples before switching away from the active valid state.
func NewDebouncer(minStable int) *Debouncer {
	if minStable < 1 {
		minStable = 1
	}
	return &Debouncer{MinStableSamples: minStable}
}

// Apply returns the debounced state for the next raw Classification.
func (d *Debouncer) Apply(raw State) State {
	if d.MinStableSamples <= 1 {
		d.active = raw
		d.pending = ""
		d.pendingCount = 0
		return raw
	}

	// Never mask missing/invalid telemetry as a previous valid state.
	if raw == StateUnknown {
		d.active = StateUnknown
		d.pending = ""
		d.pendingCount = 0
		return StateUnknown
	}

	// Initialize from empty or unknown state immediately.
	if d.active == "" || d.active == StateUnknown {
		d.active = raw
		d.pending = ""
		d.pendingCount = 0
		return raw
	}

	if raw == d.active {
		d.pending = ""
		d.pendingCount = 0
		return d.active
	}

	if raw == d.pending {
		d.pendingCount++
	} else {
		d.pending = raw
		d.pendingCount = 1
	}

	if d.pendingCount >= d.MinStableSamples {
		d.active = d.pending
		d.pending = ""
		d.pendingCount = 0
	}
	return d.active
}
