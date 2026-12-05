"""Draw the report's empirical JOB-light cardinality error curves."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def plot(target):
    with (ROOT / "results/joblight_cardinalities.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(7.2, 2.8), constrained_layout=True)
    for col, label, color, style in [
        ("local_pg_cardinality", "PostgreSQL 11.5", "#555555", ":"),
        ("local_deepdb_cardinality", "DeepDB relationship 1M", "#27746f", "-"),
        ("rdc10m_cardinality", "DeepDB RDC 10M", "#8e4131", "--"),
    ]:
        values = sorted(float(r[col + "_qerror"]) for r in rows)
        ax.step([1] + values, [0] + [(i+1)/len(values) for i in range(len(values))],
                where="post", label=label, color=color, ls=style, lw=1.8)
    ax.set_xscale("log")
    ax.set(xlim=(1, 4500), ylim=(0, 1.03), xlabel="Cardinality Q-error (log scale)",
           ylabel="Fraction of queries at\nor below this error")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(which="major", alpha=.2)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.savefig(target, dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    plot(parser.parse_args().output)
