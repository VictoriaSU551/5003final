"""Evaluate frozen IMDB-held-out runtime models on newly timed PostgreSQL plans."""

import argparse
import csv
import json
import hashlib
import math
import statistics
import sys
from copy import deepcopy
from pathlib import Path

from run_bridge_inference import (FEATURES, HERE, PLAN, check_hash, digest, predict, read_json,
                                  set_postgres_cards, verified_model, write_csv)


def identity_digest(rows):
    ids = sorted((int(r["plan_index"]), int(r["query_id"]), r["sql_sha256"]) for r in rows)
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def terminal_versions_from_cards(plans, stats, mapping, card_path):
    with card_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    cards = {int(r["query_id"]): r for r in rows}
    if len(cards) != len(rows) or set(cards) != {int(r["query_id"]) for r in mapping.values()}:
        raise ValueError("Local estimator and target query IDs do not match")

    def walk(plan):
        yield plan.plan_parameters
        for child in plan.children:
            yield from walk(child)

    variants = {key: deepcopy(plans) for key in ("terminal_local", "terminal_log_midpoint")}
    gate = []
    for i, plan in enumerate(plans):
        ident = mapping[i]
        qid = int(ident["query_id"])
        card = cards[qid]
        top = plan.plan_parameters
        scans = sorted(stats.table_stats[node.table].relname for node in walk(plan) if hasattr(node, "table"))
        expected_tables = sorted(card["tables"].split(","))
        if (ident["sql_sha256"] != card["sql_sha256"] or scans != expected_tables
                or any(p.workers_planned != 0 for p in walk(plan))
                or top.op_name != "Aggregate" or len(plan.children) != 1 or hasattr(top, "filter_columns")
                or [(v.aggregation, v.columns) for v in top.output_columns] != [("COUNT", [])]):
            raise ValueError(f"Local plan {i} does not represent an unfiltered scalar COUNT over the matched joins")
        child = plan.children[0].plan_parameters
        if child.op_name not in ("Hash Join", "Merge Join", "Nested Loop") or child.est_card != top.est_children_card:
            raise ValueError(f"Unexpected final join semantics in plan {i}")
        pg = child.est_card
        local = float(card["local_deepdb_cardinality"])
        if not (math.isfinite(local) and math.isfinite(pg) and local > 0 and pg > 0):
            raise ValueError(f"Invalid input cardinality for query {qid}")
        midpoint = math.sqrt(pg * local)
        for key, estimate in (("terminal_local", local), ("terminal_log_midpoint", midpoint)):
            node = variants[key][i]
            node.children[0].plan_parameters.dd_est_card = estimate
            node.plan_parameters.dd_est_children_card = estimate
        gate.append(dict(plan_index=i, query_id=qid, join_type=child.op_name, pg_rows=pg, local_rows=local,
                         midpoint_rows=midpoint, sql_sha256=ident["sql_sha256"]))
    return variants, gate


def score(output, timings, prefix="local_runtime"):
    import numpy as np

    with timings.open(encoding="utf-8-sig", newline="") as src:
        timing_rows = list(csv.DictReader(src))
    predictions_path = output / (prefix + "_predictions.csv")
    summary_path = output / (prefix + "_summary.json")
    summary = read_json(summary_path)
    check_hash(predictions_path, summary["predictions_sha256"])
    hashes = summary.get("raw_input_sha256", summary.get("input_sha256"))
    if identity_digest(timing_rows) != hashes["ordered_plan_query_sql_map"]:
        raise ValueError("SQL, query ID or plan index mismatch between timing and inference")
    with predictions_path.open(encoding="utf-8", newline="") as src:
        predictions = list(csv.DictReader(src))
    seen, truth = set(), {}
    for row in timing_rows:
        qid = int(row["query_id"])
        if qid in seen:
            raise ValueError("Duplicate local timing identity")
        seen.add(qid)
        if "status" in row and ((row["status"] == "measured") != bool(row["runtime_ms"]) or
                                row["status"] not in ("measured", "timeout", "error")):
            raise ValueError(f"Inconsistent timing status for query {qid}")
        if row["runtime_ms"]:
            seconds = float(row["runtime_ms"]) / 1000
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f"Invalid measured runtime for query {qid}")
            truth[qid] = seconds
    if not truth or not seen.issubset({int(r["query_id"]) for r in predictions}):
        raise ValueError("Missing observed runtimes or mismatched timing identities")
    groups, scored = {}, []
    for row in predictions:
        qid = int(row["query_id"])
        if qid not in truth:
            continue
        ratio = float(row["predicted_s"]) / truth[qid]
        row.update(runtime_s=truth[qid], q_error=max(ratio, 1 / ratio))
        scored.append(row)
        groups.setdefault((row["model_training_cards"], row["input_cards"], int(row["seed"])), []).append(
            (qid, ratio, row["q_error"]))
    metrics = []
    for (mode, condition, seed), values in sorted(groups.items()):
        ids, ratios, errors = zip(*values)
        if len(ids) != len(truth) or set(ids) != set(truth):
            raise ValueError(f"Missing predictions for {mode} seed {seed}")
        metrics.append(dict(model_training_cards=mode, input_cards=condition, seed=seed, queries=len(truth),
                            median_q=float(np.median(errors)), p95_q=float(np.percentile(errors, 95)),
                            max_q=float(np.max(errors)), median_predicted_over_actual=float(np.median(ratios))))
    write_csv(output / (prefix + "_evaluation.csv"), scored)
    write_csv(output / (prefix + "_metrics.csv"), metrics)
    keys = sorted({(r["model_training_cards"], r["input_cards"]) for r in metrics})
    summary.update(timings_sha256=digest(timings), num_timed_queries=len(truth),
                   timed_out_queries=sum(r.get("status") == "timeout" for r in timing_rows),
                   errored_queries=sum(r.get("status") == "error" for r in timing_rows),
                   mean_seed_median_q={f"{m}/{c}": statistics.mean(r["median_q"] for r in metrics
                                                                  if (r["model_training_cards"], r["input_cards"]) == (m,c))
                                       for m, c in keys})
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary["mean_seed_median_q"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, help="ZeroShot parsed PostgreSQL workload JSON")
    parser.add_argument("--mapping", type=Path, help="CSV with plan_index, query_id")
    parser.add_argument("--timings", type=Path, help="Scoring CSV with query_id and runtime_ms (blank for failures)")
    parser.add_argument("--score-only", action="store_true", help="Score predictions already written to --output")
    parser.add_argument("--terminal-cards", type=Path, help="Add terminal-join conditions using the matched cardinality CSV")
    parser.add_argument("--zeroshot", type=Path, default=HERE.parent / "ZeroShot")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if args.score_only:
        if not args.timings:
            parser.error("--score-only requires --timings")
        score(args.output, args.timings)
        if args.terminal_cards:
            score(args.output, args.timings, "local_terminal")
        return
    if not args.plans or not args.mapping:
        parser.error("Inference requires --plans and --mapping")
    root = args.zeroshot.resolve()
    sys.path.insert(0, str(root))
    import dgl
    import numpy as np
    import torch
    from full_reproduction import prediction_records
    from models.dataset.dataset_creation import read_workload_runs
    from models.dataset.plan_graph_batching.postgres_plan_batching import postgres_plan_collator

    torch.set_num_threads(1)
    dgl.utils.set_num_threads(1)
    archive = root / "output/full_reproduction"
    manifest = read_json(archive / "manifest.json")
    hashes = {"local_plans": digest(args.plans),
              PLAN: check_hash(root / PLAN, manifest["inputs"][PLAN])}
    stats = read_json(archive / "statistics/imdb/statistics.json")
    plans, db_stats = read_workload_runs([args.plans])
    official, official_db_stats = read_workload_runs([root / PLAN])
    with args.mapping.open(encoding="utf-8-sig", newline="") as src:
        mapping_rows = list(csv.DictReader(src))
    mapping = {int(r["plan_index"]): r for r in mapping_rows}
    if (not plans or sorted(mapping) != list(range(len(plans))) or len(mapping_rows) != len(mapping)
            or len({int(r["query_id"]) for r in mapping_rows}) != len(mapping)):
        raise ValueError("Missing or duplicate local plan identities")
    hashes["ordered_plan_query_sql_map"] = identity_digest(mapping_rows)
    for plan in plans:
        # The upstream collator returns runtimes separately. predict() only reads graph/feature tensors.
        plan.plan_runtime = 0.0
        set_postgres_cards(plan)
    terminal_versions, gate = {}, []
    if args.terminal_cards:
        terminal_versions, gate = terminal_versions_from_cards(plans, db_stats[0], mapping, args.terminal_cards)
    records, interventions = [], []
    for mode, feature_name, seeds in (("postgres", "PostgresEstSystemCardDetail", (0, 1)),
                                      ("deepdb", FEATURES, (0, 1, 2))):
        test = postgres_plan_collator(list(enumerate(plans)), feature_statistics=stats, db_statistics=db_stats,
                                      plan_featurization_name=feature_name)
        control = postgres_plan_collator(list(enumerate(official)), feature_statistics=stats,
                                         db_statistics=official_db_stats, plan_featurization_name=feature_name)
        terminal_batches = {}
        if mode == "deepdb":
            terminal_batches = {key: postgres_plan_collator(list(enumerate(value)), feature_statistics=stats,
                                                            db_statistics=db_stats, plan_featurization_name=feature_name)
                                for key, value in terminal_versions.items()}
        for seed in seeds:
            model, csv_path = verified_model(root, manifest, stats, mode, seed, feature_name, hashes)
            _, saved = prediction_records(csv_path)
            indices, _, saved_seconds = zip(*saved)
            if list(indices) != list(range(len(official))):
                raise ValueError("Invalid source workload control")
            np.testing.assert_allclose(predict(model, control), saved_seconds, rtol=1e-5, atol=1e-6)
            estimates = predict(model, test)
            for i, estimate in enumerate(estimates):
                records.append(dict(model_training_cards=mode, input_cards="postgres", seed=seed, plan_index=i,
                                    query_id=int(mapping[i]["query_id"]), predicted_s=float(estimate)))
            if terminal_batches:
                conditions = {"postgres": estimates}
                conditions.update({k: predict(model, batch) for k, batch in terminal_batches.items()})
                for key, values in conditions.items():
                    for i, value in enumerate(values):
                        interventions.append(dict(model_training_cards=mode, input_cards=key, seed=seed, plan_index=i,
                                                  query_id=int(mapping[i]["query_id"]), predicted_s=float(value)))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "local_runtime_predictions.csv", records)
    summary = dict(total_plans=len(plans), raw_input_sha256=hashes, all_official_controls_passed=True,
                   predictions_sha256=digest(args.output / "local_runtime_predictions.csv"),
                   runtime_labels="Zero placeholders for inference. Score measured queries only.",
                   fit="No local tuning, recalibration, or retraining.", torch=str(torch.__version__))
    (args.output / "local_runtime_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Predicted {len(plans)} plans with five frozen checkpoints")
    if interventions:
        write_csv(args.output / "local_terminal_predictions.csv", interventions)
        write_csv(args.output / "local_terminal_gate.csv", gate)
        terminal_summary = dict(total_plans=len(plans), eligible=len(gate), input_sha256=hashes,
                                model_training_cards="deepdb", seeds=[0, 1, 2],
                                local_cardinality_sha256=digest(args.terminal_cards),
                                predictions_sha256=digest(args.output / "local_terminal_predictions.csv"))
        (args.output / "local_terminal_summary.json").write_text(
            json.dumps(terminal_summary, indent=2) + "\n", encoding="utf-8")
    if args.timings:
        score(args.output, args.timings)
        if args.terminal_cards:
            score(args.output, args.timings, "local_terminal")


if __name__ == "__main__":
    main()
