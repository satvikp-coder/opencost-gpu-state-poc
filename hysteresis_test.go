package classifier

import (
	"reflect"
	"testing"
)

func TestDebouncer(t *testing.T) {
	tests := []struct {
		name      string
		minStable int
		in        []State
		want      []State
	}{
		{
			name:      "pass_through_N1",
			minStable: 1,
			in:        []State{StateIdle, StateComputeBound, StateIdle, StateUnknown},
			want:      []State{StateIdle, StateComputeBound, StateIdle, StateUnknown},
		},
		{
			name:      "single_spike_suppressed_N2",
			minStable: 2,
			in:        []State{StateMemoryBoundDecode, StateComputeBound, StateMemoryBoundDecode},
			want:      []State{StateMemoryBoundDecode, StateMemoryBoundDecode, StateMemoryBoundDecode},
		},
		{
			name:      "sustained_transition_accepted_N2",
			minStable: 2,
			in:        []State{StateMemoryBoundDecode, StateComputeBound, StateComputeBound, StateIdle},
			want:      []State{StateMemoryBoundDecode, StateMemoryBoundDecode, StateComputeBound, StateComputeBound},
		},
		{
			name:      "single_and_double_spike_suppressed_N3",
			minStable: 3,
			in: []State{
				StateIdle,
				StateComputeBound,
				StateComputeBound,
				StateIdle,
				StateComputeBound,
				StateComputeBound,
				StateComputeBound,
			},
			want: []State{
				StateIdle,
				StateIdle,
				StateIdle,
				StateIdle,
				StateIdle,
				StateIdle,
				StateComputeBound,
			},
		},
		{
			name:      "unknown_emitted_immediately_and_resets_streak",
			minStable: 2,
			in: []State{
				StateMemoryBoundDecode,
				StateComputeBound,
				StateUnknown,
				StateComputeBound,
			},
			want: []State{
				StateMemoryBoundDecode,
				StateMemoryBoundDecode,
				StateUnknown,
				StateComputeBound,
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			d := NewDebouncer(tc.minStable)
			got := make([]State, 0, len(tc.in))
			for _, st := range tc.in {
				got = append(got, d.Apply(st))
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("got %v, want %v", got, tc.want)
			}
		})
	}
}

func TestDebouncer_VideoDecode(t *testing.T) {
	d := NewDebouncer(2)
	in := []State{StateIdle, StateVideoDecode, StateIdle, StateIdle}
	want := []State{StateIdle, StateIdle, StateIdle, StateIdle}
	for i, s := range in {
		if got := d.Apply(s); got != want[i] {
			t.Fatalf("step %d: got %s want %s", i, got, want[i])
		}
	}
	d = NewDebouncer(2)
	in = []State{StateIdle, StateVideoDecode, StateVideoDecode}
	want = []State{StateIdle, StateIdle, StateVideoDecode}
	for i, s := range in {
		if got := d.Apply(s); got != want[i] {
			t.Fatalf("sustained step %d: got %s want %s", i, got, want[i])
		}
	}
}
