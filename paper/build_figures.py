"""Rebuild publication figures and numerical tables from the archived logs."""
from pathlib import Path
import ast
import csv
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

BASE = Path(__file__).resolve().parent
RESULTS = BASE.parent / "results"
FIGURES = BASE / "figures"
OXFORD, PARIS = ("roxford5k", "rparis6k")


def read(name):
    return (RESULTS / name).read_text(encoding="utf-8").splitlines()


def extract():
    record = {}
    for line in read("graph_retrieval_adaptive_row_bounds_results.txt"):
        match = re.match(r"^(\S+) (poly|global|global-cached-max|row) accepted (\S+) total (\d+) "
                         r"wrong (\d+) online median / mean / p95 ms (\[.*\])$", line)
        if match:
            gallery, method, passed, total, mismatch, times = match.groups()
            record[(gallery, method)] = dict(accepted=None if passed == "None" else int(passed),
                                              queries=int(total), mismatches=int(mismatch),
                                              latency=ast.literal_eval(times))
    latency = {}
    for line in read("graph_qdrant_system_audit_results.txt"):
        match = re.match(r"^(\S+) (Qdrant.*?) loopback ms p50/mean/p95 (\[.*?\]) "
                         r"annotated relevant fraction of raw top 10 (\S+)$", line)
        if match:
            gallery, method, times, relevance = match.groups()
            latency[(gallery, method)] = (ast.literal_eval(times), float(relevance))
    assert len(record) == len(latency) == 8
    return record, latency


def write_tables(record, latency):
    with (RESULTS / "paper_metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("level", "gallery", "method", "queries", "early_queries", "mismatches",
                         "p50_ms", "mean_ms", "p95_ms", "raw_top10_relevance"))
        for (name, method), item in record.items():
            writer.writerow(("reranking", name, method, item["queries"], item["accepted"],
                             item["mismatches"], *item["latency"], ""))
        for (name, method), (times, relevance) in latency.items():
            writer.writerow(("qdrant", name, method, 70, "", "", *times, relevance))


def pipeline():
    fig, ax = plt.subplots(figsize=(8.5, 3.15))
    ax.set(xlim=(0, 12), ylim=(0, 5.25))
    ax.axis("off")

    def box(x, y, width, text, background):
        patch = FancyBboxPatch((x, y), width, .76, boxstyle="round,pad=0.08,rounding_size=0.08",
                               linewidth=.9, edgecolor="#385468", facecolor=background)
        ax.add_patch(patch)
        ax.text(x+width/2, y+.38, text, ha="center", va="center", size=9.3, color="#162a37")

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a,
                    arrowprops=dict(arrowstyle="->", color="#385468", linewidth=1.1))

    ax.text(.12, 4.74, "OFFLINE", weight="bold", color="#234d60", size=9)
    box(1.3, 4.15, 2.25, "Gallery embeddings", "#e2eff2")
    box(4.2, 4.15, 2.45, "Similarity graph", "#e2eff2")
    box(7.33, 4.15, 3.45, "Shift-invert basis and\nper-image error factors", "#e2eff2")
    arrow((3.60, 4.53),(4.14, 4.53))
    arrow((6.70, 4.53),(7.27, 4.53))
    ax.plot([.15,11.85],[3.62,3.62],color="#b5c5ce",lw=.65)
    ax.text(.12, 3.21, "ONLINE", weight="bold", color="#234d60", size=9)
    box(1.3, 2.4, 2.25, "Query and Qdrant\nnearest neighbors", "#f4f7f8")
    box(4.2, 2.4, 2.45, "Sparse query scores", "#f4f7f8")
    box(7.33, 2.4, 3.45, "Cached scores and\nscore interval check", "#f4f7f8")
    arrow((3.60,2.78),(4.14,2.78))
    arrow((6.70,2.78),(7.27,2.78))
    arrow((9.06,4.06),(9.06,3.25))
    box(4.9,.65,2.65,"Chebyshev fallback","#fff1d7")
    box(8.25,.65,2.28,"Top-ten set","#e2eff2")
    ax.text(7.37,1.78,"Intervals overlap",ha="right",size=8)
    ax.text(9.67,1.78,"Separated",ha="left",size=8)
    arrow((8.20,2.34),(6.34,1.48))
    arrow((9.42,2.34),(9.41,1.48))
    arrow((7.64,1.03),(8.17,1.03))
    fig.savefig(FIGURES / "pipeline.pdf", bbox_inches="tight", pad_inches=.11)
    plt.close(fig)


def outcomes(record, latency):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.45), layout="constrained")
    x, w = np.arange(2), .24
    colors = ["#788d99", "#385a70", "#2b887e"]
    sets = (OXFORD, PARIS)
    for i, (name, label) in enumerate((("global-cached-max", "Uniform bound (shared maximum)"),
                                     ("row", "Per-image bound"))):
        values = [record[(key, name)]["accepted"] for key in sets]
        bars = axes[0].bar(x+(i-.5)*w, values, w, color=colors[i+1], label=label)
        axes[0].bar_label(bars, fontsize=9, padding=4)
    for i, (name, label) in enumerate((("Qdrant HNSW", "HNSW"),
                                     ("Qdrant + polynomial", "HNSW + Chebyshev"),
                                     ("Qdrant + row bounds", "HNSW + per-image bound"))):
        values = [latency[(key, name)][0][1] for key in sets]
        bars = axes[1].bar(x+(i-1)*w, values, w, color=colors[i], label=label)
        axes[1].bar_label(bars, fmt="%.2f", fontsize=8, padding=4)
    axes[0].set(ylabel="Queries returned early (out of 70)", ylim=(0,78),
                title="(a) Early returns ($r=192$, $t=64$)")
    axes[1].set(ylabel="Mean latency (ms)", ylim=(0,6.45), title="(b) Local Qdrant requests")
    for ax in axes:
        ax.set_xticks(x, ["Oxford", "Paris"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.20)
        ax.set_axisbelow(True)
        ax.legend(loc="upper center", bbox_to_anchor=(.5,-.13), frameon=False, fontsize=8)
    fig.savefig(FIGURES / "outcomes.pdf")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    tables = extract()
    write_tables(*tables)
    pipeline()
    outcomes(*tables)
