"""Run the full benchmark, write results.json and docs/images/*.png.

Usage:  python scripts/run_benchmark.py
All figures are plotted from the measured data in results.json.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cuckoo_engine.benchmark import run_all

ROOT = os.path.join(os.path.dirname(__file__), "..")
IMG = os.path.join(ROOT, "docs", "images")


def main():
    os.makedirs(IMG, exist_ok=True)
    results = run_all(n=60_000)
    with open(os.path.join(ROOT, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2))

    configs = results["head_to_head"]["configs"]
    approx = [c for c in configs if c["structure"] != "python-set-exact"]
    names = [c["structure"] for c in approx]
    colours = ["#2563eb" if n.startswith("cuckoo") else "#f59e0b"
               for n in names]

    # 1. Bits per element at matched FPR targets
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bars = ax.bar(names, [c["bits_per_element"] for c in approx],
                  color=colours)
    for bar, c in zip(bars, approx):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{c['bits_per_element']:.2f}", ha="center", fontsize=9)
    ax.set_ylabel("bits per element (lower is better)")
    ax.set_title("Memory at matched false-positive targets "
                 "(n=60,000, measured)")
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "bits_per_element.png"), dpi=150)
    plt.close(fig)

    # 2. Throughput comparison (log scale; set shown for honesty)
    ops = ["insert_ops_per_sec", "lookup_hit_ops_per_sec",
           "lookup_miss_ops_per_sec"]
    labels = ["insert", "lookup hit", "lookup miss"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = range(len(configs))
    width = 0.25
    for j, (op, label) in enumerate(zip(ops, labels)):
        ax.bar([i + (j - 1) * width for i in x],
               [c[op] for c in configs], width=width, label=label)
    ax.set_yscale("log")
    ax.set_ylabel("operations / second (log scale)")
    ax.set_xticks(list(x))
    ax.set_xticklabels([c["structure"] for c in configs], rotation=18,
                       ha="right")
    ax.set_title("Throughput: cuckoo vs Bloom vs exact Python set "
                 "(pure Python, measured)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "throughput.png"), dpi=150)
    plt.close(fig)

    # 3. Measured FPR vs load factor (f=12) with theory line
    sweep = results["load_factor_sweep_f12"]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot([r["actual_load"] for r in sweep],
            [r["measured_fpr"] * 100 for r in sweep],
            marker="o", label="measured FPR")
    ax.axhline(sweep[0]["theoretical_fpr"] * 100, linestyle="--",
               color="grey", label="theory 2b/2^f (full buckets)")
    ax2 = ax.twinx()
    ax2.plot([r["actual_load"] for r in sweep],
             [r["batch_insert_success_rate"] * 100 for r in sweep],
             marker="s", color="#dc2626", label="batch insert success %")
    ax.set_xlabel("load factor")
    ax.set_ylabel("false-positive rate (%)")
    ax2.set_ylabel("insert success (%)", color="#dc2626")
    ax.set_title("Cuckoo filter (f=12, b=4): FPR and insert health vs load")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center left")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fpr_vs_load_factor.png"), dpi=150)
    plt.close(fig)

    # 4. Measured vs theoretical FPR
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    xs = [c["theoretical_fpr"] * 100 for c in approx]
    ys = [c["measured_fpr"] * 100 for c in approx]
    ax.scatter(xs, ys, c=colours, s=90, zorder=3)
    for c, xv, yv in zip(approx, xs, ys):
        ax.annotate(c["structure"], (xv, yv), fontsize=8,
                    xytext=(5, 5), textcoords="offset points")
    lim = max(max(xs), max(ys)) * 1.2
    ax.plot([0, lim], [0, lim], linestyle="--", color="grey",
            label="measured = theory")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("theoretical FPR (%)")
    ax.set_ylabel("measured FPR (%)")
    ax.set_title("False-positive rate: theory vs measurement "
                 "(60,000 non-member queries each)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "fpr_theory_vs_measured.png"), dpi=150)
    plt.close(fig)

    print("Wrote results.json and 4 images to docs/images/")


if __name__ == "__main__":
    main()
