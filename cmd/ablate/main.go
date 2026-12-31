package main

import (
	"fmt"
	classifier "github.com/satvikp-coder/opencost-gpu-state-poc"
)

func main() {
	fmt.Println("=== 1. Missing DCGM_FI_PROF_* Fallback ===")
	mp := classifier.RunMissingProfAblation()
	fmt.Printf("total=%d unknown=%d false_idle=%d\n", mp.TotalSamples, mp.UnknownCount, mp.FalseIdleCount)

	fmt.Println("\n=== 2. Scrape Interval & Debounce Sensitivity (600s synthetic trace) ===")
	fmt.Println("interval_s,debounce_w,samples,flips,flip_rate,false_idle_pct,false_busy_pct")
	for _, r := range classifier.RunScrapeJitterAblation([]int{15, 30, 60}, []int{1, 3, 10}) {
		fmt.Printf("%d,%d,%d,%d,%.3f,%.2f,%.2f\n",
			r.IntervalSec, r.DebounceWindow, r.Samples, r.Flips, r.FlipRate, r.FalseIdlePct, r.FalseBusyPct)
	}

	fmt.Println("\n=== 3. Waiting Pod Parity (#4615: GPUHours=2.0, zero DCGM) ===")
	wp := classifier.RunWaitingPodParityTest(2.0)
	fmt.Printf("gpu_hours=%.2f active=%.2f standby=%.2f idle=%.2f unknown=%.2f\n",
		wp.GPUHours, wp.ActiveHours, wp.StandbyHours, wp.IdleHours, wp.UnknownHours)

	fmt.Println("\n=== 4. Mixed Multi-GPU Node (no cross-node smearing) ===")
	mg := classifier.RunMixedMultiGPUCase(classifier.DefaultThresholds())
	for _, id := range []string{"GPU-0", "GPU-1"} {
		fmt.Printf("%s state=%s reason=%q\n", id, mg[id].State, mg[id].Reason)
	}

	fmt.Println("\n=== 5. OpenCost Allocation Annotation & Bounded Prometheus Metrics ===")
	b := classifier.AnnotateAllocation(2.0, []classifier.State{
		classifier.StateComputeBound,
		classifier.StateKVPinnedStandby,
		classifier.StateIdle,
		classifier.StateUnknown,
	})
	fmt.Printf("sum=%.9f expected=%.9f\n", b.Total(), b.GPUHours)
	fmt.Print(classifier.FormatPrometheusMetrics(classifier.AllocationLabels{
		Cluster:   "demo-cluster",
		Namespace: "ml",
		Pod:       "vllm-0",
		Container: "server",
	}, b))
}
