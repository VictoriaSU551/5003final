"""Run the offline checks from a checkout or an extracted source archive."""
import csv
import hashlib
import json
import math
import sqlite3
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEEP = ROOT / "Deep DB"
ZERO = ROOT / "ZeroShot" / "results"
JOINT = ROOT / "5003final"


def run(folder, *arguments):
    subprocess.run([sys.executable, "-B", *arguments], cwd=folder, check=True)


def check_query_59():
    sql = DEEP / "code/benchmarks/job-light/sql/job_light_queries.sql"
    original = sql.read_text(encoding="utf-8-sig").splitlines()[59]
    with sqlite3.connect(":memory:") as db:
        db.executescript((ROOT / "example/films.sql").read_text(encoding="utf-8"))
        rewrite = (ROOT / "example/grouped_count.sql").read_text(encoding="utf-8")
        for expected in (13, 0):
            direct = db.execute(original).fetchone()[0]
            grouped = db.execute(rewrite).fetchone()[0]
            if direct != expected or grouped != expected:
                raise ValueError(f"Query 59 expected {expected}, got {direct} and {grouped}")
            db.execute("DELETE FROM movie_keyword")
    print("Query 59: original and grouped counts agree on both synthetic cases.")


def check_zeroshot():
    manifest = json.loads((ZERO / "manifest.json").read_bytes())
    for figure, source in manifest["sources"].items():
        for name, expected in source["published_file_sha256"].items():
            path = ZERO / figure / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Changed result file: {path}")

    for figure, detail, summary, keys in [
        ("figure4", "per_seed_metrics.csv", "aggregate_metrics.csv", ("database", "method")),
        ("figure7", "per_seed.csv", "summary.csv", ("method", "scale", "subset")),
    ]:
        groups = defaultdict(dict)
        with (ZERO / figure / detail).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = tuple(row[k] for k in keys)
                seed = int(row["seed"])
                if seed in groups[key]:
                    raise ValueError(f"Duplicate seed for {key}")
                groups[key][seed] = row
        with (ZERO / figure / summary).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = tuple(row[k] for k in keys)
                trials = groups.pop(key)
                if set(trials) != {0, 1, 2}:
                    raise ValueError(f"Missing seed for {key}")
                for metric in ("median_q_error", "p95_q_error", "max_q_error"):
                    actual = statistics.mean(float(t[metric]) for t in trials.values())
                    if not math.isclose(actual, float(row[metric + "_mean"]), rel_tol=1e-9):
                        raise ValueError(f"Mismatch in {key}, {metric}")
        if groups:
            raise ValueError(f"Missing summaries for {list(groups)}")
    print("ZeroShot: verified result hashes and recomputed three-seed summaries for Figures 4 and 7.")


if __name__ == "__main__":
    check_query_59()
    run(DEEP, "output/results/guoao_experiments/verify_results.py", "--repo-root", ".")
    check_zeroshot()
    run(JOINT, "scripts/verify_tables.py")
    run(JOINT, "scripts/workload_sensitivity.py")
    run(JOINT, "-m", "unittest", "discover", "-s", "tests", "-v")
    print("All offline checks passed.")
