"""Recompute comparable latency and throughput from recorded, checked event samples."""

import csv
import json
import math
from pathlib import Path



def summary(values, work, unit):
    if not values or any(not math.isfinite(t) or t <= 0 for t in values):
        raise ValueError("Expected finite positive CUDA event latencies")
    # The CUDA benchmark records the upper middle sample for even counts.
    middle = sorted(values)[len(values)//2]
    return dict(
        samples=len(values), median_ms=middle, rate=work / middle / 1e6, unit=unit
    )


def read(path):
    path = Path(path)
    rows = []
    if path.suffix == ".csv":
        groups = {}
        with path.open(newline="") as f:
            for item in csv.DictReader(f):
                n, b, s, i = (
                    int(item[k])
                    for k in ("elements", "threads", "read_stride", "sample")
                )
                samples = groups.setdefault((n, b, s), {})
                ms = float(item["ms"])
                if (
                    min(n, b, s, i) <= 0
                    or i in samples
                    or not math.isclose(
                        summary([ms], 8 * n, "GB/s")["rate"],
                        float(item["logical_GB_s"]),
                        rel_tol=2e-5,
                        abs_tol=1e-6,
                    )
                ):
                    raise ValueError(
                        "Invalid copy dimensions, repeated sample or inconsistent rate"
                    )
                samples[i] = ms
        for (n, b, s), samples in groups.items():
            if set(samples) != set(range(1, 16)):
                raise ValueError("Expected all 15 copy samples")
            rows.append(
                dict(
                    elements=n,
                    threads=b,
                    stride=s,
                    **summary(list(samples.values()), 8 * n, "logical GB/s"),
                )
            )
    else:
        for case in json.loads(path.read_text())["cases"]:
            dims = [case[k] for k in ("M", "N", "K")]
            seen = set()
            if min(dims) <= 0 or not case["results"]:
                raise ValueError("Invalid shape or missing kernels")
            for kernel in case["results"]:
                times = kernel["latencies_ms"]
                name = kernel["kernel"]
                if (
                    name in seen
                    or kernel["valid"] is not True
                    or len(times) != case["iterations"]
                ):
                    raise ValueError("Missing samples, duplicate or failed kernel")
                seen.add(name)
                stats = summary(times, 2 * math.prod(dims), "GFLOP/s")
                if not math.isclose(
                    stats["median_ms"], kernel["p50_ms"], rel_tol=1e-5
                ) or not math.isclose(stats["rate"], kernel["gflops"], rel_tol=1e-5):
                    raise ValueError("Inconsistent recorded median or throughput")
                rows.append(dict(shape=dims, kernel=name, **stats))
    if not rows:
        raise ValueError("No measurements")
    return rows
