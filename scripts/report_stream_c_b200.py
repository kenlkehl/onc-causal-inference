"""Measure a live Stream C run through the eight forwarded vLLM ports. Sends no prompts."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from statistics import mean

COUNTERS = ("e2e_request_latency_seconds_count", "generation_tokens_total", "num_preemptions_total")
GAUGES = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")


def read_gpu(gpu):
    with urllib.request.urlopen(f"http://127.0.0.1:{18800 + gpu}/metrics", timeout=8) as response:
        lines = response.read().decode().splitlines()
    data = {}
    models = set()
    for key in COUNTERS + GAUGES:
        series = [line for line in lines if line.startswith(f"vllm:{key}" + "{")]
        if len(series) != 1:
            raise ValueError(f"GPU {gpu} expected one {key} series, found {len(series)}")
        data[key] = float(series[0].split()[-1])
        match = re.search(r'model_name="([^"]+)"', series[0])
        if not match:
            raise ValueError(f"GPU {gpu} missing model label on {key}")
        models.add(match[1])
    if len(models) != 1:
        raise ValueError(f"GPU {gpu} reported multiple models")
    data["model"] = models.pop()
    return data


def summarize(samples, elapsed):
    result = {}
    for start, family in [(0, "nemotron"), (4, "gemma")]:
        replicas = [sample[start:start + 4] for sample in samples]
        rows = [gpu for sample in replicas for gpu in sample]
        models = {row["model"] for row in rows}
        if len(models) != 1 or family not in next(iter(models)).lower():
            raise ValueError(f"Unexpected {family} endpoints: {sorted(models)}")
        for prev, curr in pairwise(replicas):
            if any(b[k] < a[k] for a, b in zip(prev, curr) for k in COUNTERS):
                raise ValueError(f"{family} counter reset during measurement")
        requests, tokens, preemptions = [
            sum(b[k] - a[k] for a, b in zip(replicas[0], replicas[-1])) for k in COUNTERS
        ]
        result[family] = {
            "model": next(iter(models)),
            "requests_per_s": round(requests / elapsed, 2),
            "completion_tokens_per_s": round(tokens / elapsed, 1),
            "running_per_gpu": round(mean(r["num_requests_running"] for r in rows), 1),
            "peak_running_per_gpu": int(max(r["num_requests_running"] for r in rows)),
            "waiting_per_gpu": round(mean(r["num_requests_waiting"] for r in rows), 1),
            "queued_sample_percent": round(100 * mean(r["num_requests_waiting"] > 0 for r in rows), 1),
            "mean_kv_percent": round(100 * mean(r["kv_cache_usage_perc"] for r in rows), 2),
            "peak_kv_percent": round(100 * max(r["kv_cache_usage_perc"] for r in rows), 2),
            "preemptions": int(preemptions),
            "replicas": [
                {
                    "gpu": start + i,
                    "mean_running": round(mean(r["num_requests_running"] for r in series), 1),
                    "mean_waiting": round(mean(r["num_requests_waiting"] for r in series), 1),
                    "peak_kv_percent": round(100 * max(r["kv_cache_usage_perc"] for r in series), 2),
                }
                for i, series in enumerate(zip(*replicas, strict=True))
            ],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=60)
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    with ThreadPoolExecutor(max_workers=8) as pool:
        samples = [list(pool.map(read_gpu, range(8)))]
        start = time.monotonic()
        elapsed = 0.0
        while elapsed < args.seconds:
            time.sleep(min(5, args.seconds - elapsed))
            samples.append(list(pool.map(read_gpu, range(8))))
            elapsed = time.monotonic() - start
    print(json.dumps({"seconds": round(elapsed, 1), **summarize(samples, elapsed)}, indent=2))


if __name__ == "__main__":
    main()
