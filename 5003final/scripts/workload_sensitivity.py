"""Recreate Figures 6 and 7 and Table 12 from the archived JOB-light predictions.

Run with --csv to write all estimates to stdout. No files are modified.
"""
import argparse
import csv
import sys
from statistics import mean

from verify_tables import error, metrics, require, rows, same


SEEDS = (0, 1, 2)


def load_scores():
    plans = {}
    groups = {}
    for row in rows("joblight_bridge.csv"):
        plan = int(row["plan_index"])
        require(plan not in plans, f"Duplicate plan {plan}")
        plans[plan] = row
        tables = {name.strip() for name in row["tables"].split(",")}
        require("" not in tables and len(tables) == int(row["table_count"]),
                f"Invalid table set for plan {plan}")
        groups[plan] = ",".join(sorted(tables))

    require(set(plans) == set(range(50)), "Expected 50 archived plans")
    require(len({row["query_id"] for row in plans.values()}) == 50, "Duplicate query")
    require(len(set(groups.values())) == 18, "Expected 18 distinct table sets")
    scores = {seed: {} for seed in SEEDS}
    for row in rows("operator_runtime_predictions.csv"):
        seed, plan = int(row["seed"]), int(row["plan_index"])
        require(seed in scores and plan in plans, f"Unknown seed or plan {seed}/{plan}")
        require(plan not in scores[seed], f"Duplicate prediction for {seed}/{plan}")
        require(row["query_id"] == plans[plan]["query_id"], f"SQL mismatch for plan {plan}")
        same(1000 * float(row["runtime_s"]), plans[plan]["runtime_ms"])
        scores[seed][plan] = (error(row, "runtime_s", "pg_s"),
                              error(row, "runtime_s", "log_midpoint_s"))
    for seed in SEEDS:
        require(scores[seed].keys() == plans.keys(), f"Incomplete seed {seed}")
    return groups, scores


def summarize(groups, scores, omitted=None):
    # Drop the same queries from every seed before computing the two percentiles.
    kept = [plan for plan, group in groups.items() if group != omitted]
    result = {"omitted_tables": omitted or "", "queries_kept": len(kept)}
    pg_values, blend_values = [], []
    for seed in SEEDS:
        pg, blend = zip(*(scores[seed][plan] for plan in kept))
        pg_p95, blend_p95 = metrics(pg)[1], metrics(blend)[1]
        result[f"pg_p95_seed_{seed}"] = pg_p95
        result[f"blend_p95_seed_{seed}"] = blend_p95
        pg_values.append(pg_p95)
        blend_values.append(blend_p95)
    pg_mean, blend_mean = mean(pg_values), mean(blend_values)
    result["pg_mean_p95"] = pg_mean
    result["blend_mean_p95"] = blend_mean
    result["reduction_pct"] = 100 * (pg_mean - blend_mean) / pg_mean
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", action="store_true",
                        help="Print CSV with the full workload first, then each omission.")
    args = parser.parse_args()
    groups, scores = load_scores()
    full = summarize(groups, scores)
    omissions = [summarize(groups, scores, group) for group in sorted(set(groups.values()))]
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=full.keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows([full, *omissions])
        return

    print("Runtime Q-error on 50 archived plans (lower is better)")
    for seed in SEEDS:
        pg, blend = full[f"pg_p95_seed_{seed}"], full[f"blend_p95_seed_{seed}"]
        print(f"Seed {seed} P95: PostgreSQL {pg:.3f}, blend {blend:.3f}, change {blend - pg:+.3f}")
    print(f"Mean P95: {full['pg_mean_p95']:.3f} to {full['blend_mean_p95']:.3f} "
          f"({full['reduction_pct']:.2f}% reduction)")
    improved = sum(row["reduction_pct"] > 0 for row in omissions)
    print(f"Lower mean P95 in {improved}/{len(omissions)} overlapping subsets.")
    for label, select in (("Smallest", min), ("Largest", max)):
        row = select(omissions, key=lambda item: item["reduction_pct"])
        print(f"{label} reduction: {row['reduction_pct']:.2f}% "
              f"({row['pg_mean_p95']:.3f} to {row['blend_mean_p95']:.3f}), "
              f"omitting {row['omitted_tables']} ({row['queries_kept']} queries kept)")


if __name__ == "__main__":
    main()
