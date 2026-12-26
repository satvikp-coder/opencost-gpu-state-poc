#!/usr/bin/env python3
"""Optional stdlib-only GPU trace collector matching cmd/replay's CSV schema.

Probes `dcgmi` availability first. When DCGM profiling is unavailable (e.g.,
restricted container or T4 without profiling privileges), falls back to
`nvidia-smi` for VRAM only and leaves profiling columns blank ("") rather than
proxying or fabricating GR_ENGINE/TENSOR/DRAM ratios from utilization.gpu.
"""

import argparse
import csv
import datetime as dt
import shutil
import subprocess
import sys
import time

CSV_HEADER = [
    "timestamp",
    "DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO",
    "DCGM_FI_PROF_PIPE_TENSOR_UTIL_RATIO",
    "DCGM_FI_PROF_DRAM_UTIL_RATIO",
    "DCGM_FI_DEV_FB_USED",
    "DCGM_FI_DEV_FB_FREE",
]


def query_nvidia_smi_vram():
    cmd = [
        "nvidia-smi",
        "--query-gpu=memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    first = out.splitlines()[0].split(",")
    return first[0].strip(), first[1].strip()


def main():
    parser = argparse.ArgumentParser(description="Collect GPU trace CSV for cmd/replay.")
    parser.add_argument("-o", "--output", default="traces/gpu_trace.csv", help="Output CSV path")
    parser.add_argument("-n", "--samples", type=int, default=10, help="Number of samples")
    parser.add_argument("-i", "--interval", type=float, default=1.0, help="Interval in seconds")
    parser.add_argument("--dry-run", action="store_true", help="Probe tools and print header without sampling")
    args = parser.parse_args()

    has_dcgmi = shutil.which("dcgmi") is not None
    has_nvidia_smi = shutil.which("nvidia-smi") is not None

    if args.dry_run:
        print(f"dcgmi={has_dcgmi} nvidia-smi={has_nvidia_smi}")
        print(",".join(CSV_HEADER))
        return 0

    if not has_nvidia_smi:
        print("error: nvidia-smi not found; cannot sample GPU metrics", file=sys.stderr)
        return 1

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        for idx in range(args.samples):
            ts = dt.datetime.now(dt.timezone.utc).isoformat()
            used, free = query_nvidia_smi_vram()
            # Never proxy profiling counters from utilization.gpu.
            writer.writerow([ts, "", "", "", used, free])
            f.flush()
            if idx + 1 < args.samples:
                time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
