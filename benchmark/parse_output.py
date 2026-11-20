"""Parse benchmark output.txt and generate a CSV table.

Usage: python3 parse_output.py [output.txt]
Output: output.csv in current directory
"""

import csv
import re
import sys


def parse_output(filepath):
    with open(filepath, "r") as f:
        content = f.read()

    lines = content.split("\n")
    results = []
    current_dtype = None

    for line in lines:
        if "dtype=torch.float16" in line:
            current_dtype = "float16"
        elif "dtype=torch.bfloat16" in line:
            current_dtype = "bfloat16"
        elif "dtype=torch.float32" in line:
            current_dtype = "tfloat32"

        if not line.startswith("SUCCESS"):
            continue

        parts = line.split()
        if len(parts) < 7:
            continue

        latency_torch = float(parts[1])
        latency_gems = float(parts[2])
        speedup = latency_torch / latency_gems
        tflops = float(parts[4])
        gbps_torch = float(parts[5])
        gbps_gems = float(parts[6])

        mthreads_meta = re.search(
            r"'group_size':\s*(\d+),\s*'M':\s*(\d+),\s*"
            r"'N':\s*(\d+),\s*'K':\s*(\d+)",
            line,
        )
        mthreads_shapes = re.search(
            r"torch\.Size\(\[(\d+),\s*(\d+)\]\),\s*"
            r"torch\.Size\(\[(\d+),\s*(\d+),\s*(\d+)\]\),\s*"
            r"torch\.Size\(\[(\d+)\]\),\s*"
            r"torch\.Size\(\[(\d+),\s*(\d+)\]\)",
            line,
        )
        tensor_shapes = re.search(
            r"torch\.Size\(\[(\d+),\s*(\d+)\]\),\s*"
            r"torch\.Size\(\[(\d+),\s*(\d+),\s*(\d+)\]\),\s*"
            r"torch\.Size\(\[(\d+)\]\)",
            line,
        )
        if mthreads_meta:
            e = int(mthreads_meta.group(1))
            total_M = int(mthreads_meta.group(2))
            n = int(mthreads_meta.group(3))
            k = int(mthreads_meta.group(4))
        elif mthreads_shapes:
            total_M = int(mthreads_shapes.group(1))
            k = int(mthreads_shapes.group(2))
            e = int(mthreads_shapes.group(3))
            n = int(mthreads_shapes.group(4))
        elif tensor_shapes:
            total_M = int(tensor_shapes.group(1))
            k = int(tensor_shapes.group(2))
            e = int(tensor_shapes.group(3))
            n = int(tensor_shapes.group(5))
        else:
            entries = re.findall(
                r"\[(\d+),\s*(\d+),\s*(\d+),\s*\d+,\s*\d+,\s*\d+\]",
                line,
            )

        if not mthreads_meta and not mthreads_shapes and not tensor_shapes and entries:
            total_M = sum(int(e[0]) for e in entries)
            n = int(entries[0][1])
            k = int(entries[0][2])
            e = len(entries)
        elif not mthreads_meta and not mthreads_shapes and not tensor_shapes:
            total_M, n, k, e = 0, 0, 0, 0

        results.append({
            "dtype": current_dtype or "?",
            "total_M": total_M,
            "n": n,
            "k": k,
            "e": e,
            "torch_ms": latency_torch,
            "gems_ms": latency_gems,
            "speedup": speedup,
            "tflops": tflops,
            "torch_gbps": gbps_torch,
            "gems_gbps": gbps_gems,
        })

    return results


def write_csv(results, filepath):
    fieldnames = [
        "dtype", "M", "N", "K", "E",
        "Torch_ms", "Gems_ms", "Speedup",
        "TFLOPS", "Torch_GBPS", "Gems_GBPS",
    ]

    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "dtype": r["dtype"],
                "M": r["total_M"],
                "N": r["n"],
                "K": r["k"],
                "E": r["e"],
                "Torch_ms": f"{r['torch_ms']:.3f}",
                "Gems_ms": f"{r['gems_ms']:.3f}",
                "Speedup": f"{r['speedup']:.3f}",
                "TFLOPS": f"{r['tflops']:.1f}",
                "Torch_GBPS": f"{r['torch_gbps']:.1f}",
                "Gems_GBPS": f"{r['gems_gbps']:.1f}",
            })

    print(f"Saved {len(results)} results to {filepath}")

    below = [r for r in results if r["speedup"] < 0.9]
    if below:
        print(f"\nBelow 0.9x: {len(below)} configs")
        for r in below:
            print(
                f"  M={r['total_M']}, N={r['n']}, K={r['k']}, E={r['e']} "
                f"({r['dtype']}): {r['speedup']:.3f}"
            )


if __name__ == "__main__":
    filepath = sys.argv[1] if len(sys.argv) > 1 else "output.txt"
    results = parse_output(filepath)
    out_csv = "output.csv"
    write_csv(results, out_csv)
