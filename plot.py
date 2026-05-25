#!/usr/bin/env python3

import argparse
import csv
from collections import defaultdict


def parse_args():
    parser = argparse.ArgumentParser(description="Plot phase retrieval convergence curves.")
    parser.add_argument("--input", default="results/convergence.csv")
    parser.add_argument("--output", default="results/convergence.png")
    return parser.parse_args()


def main():
    args = parse_args()

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required: python3 -m pip install matplotlib") from exc

    rows = defaultdict(lambda: {"time": [], "rel": []})
    with open(args.input, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["algorithm"]
            rows[name]["time"].append(float(row["time_sec"]))
            rows[name]["rel"].append(float(row["relative_error"]))

    if not rows:
        raise SystemExit(f"no data found in {args.input}")

    plt.figure(figsize=(8, 5), dpi=160)
    for name in ("ILM1", "ILM2", "WF"):
        if name in rows:
            plt.semilogy(rows[name]["time"], rows[name]["rel"], marker="o", markersize=3, label=name)

    plt.xlabel("wall-clock time (s)")
    plt.ylabel("relative error")
    plt.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output)


if __name__ == "__main__":
    main()
