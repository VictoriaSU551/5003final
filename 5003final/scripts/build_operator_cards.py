"""Replay the trusted 1M relationship ensemble on base-scale JOB-light subplans.

Use the DeepDB reproduction environment and PYTHONHASHSEED=1. Prepare the SQL
identity bridge first. The estimator consumes only predicates, relation names,
operator types, planned workers and planner row counts.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys


MODEL_HASH = "b97d8732f2219e4d4593516f39762af2d898f613493c9badef57f52b18b86d86"
PLAN_HASH = "72979e6a137ae749ef5d53ac9cf55082f15b178cebb104fc21286cfbb4bca645"
SQL_HASH = "e61da91710ce62d3669be70a8ded2499c6de1d759fcfac9a954b939465e76fdb"
IDENTITY_HASH = "947fa586443f9808fd27299a3b3b017c49e40614b8d56d0e8847db3c0e2af39e"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan_filters(tree, stats, join_columns):
    """Separate scalar filters and validate planner-transitive join equalities."""
    if not tree:
        return set()
    if tree["children"]:
        if tree["operator"] != "AND":
            raise ValueError("Unsupported Boolean predicate")
        return set.union(*(plan_filters(c, stats, join_columns) for c in tree["children"]))
    value = tree["literal"]
    column = stats["column_stats"][tree["column"]]
    if isinstance(value, str):
        left = column["tablename"] + "." + column["attname"]
        if tree["operator"] != "=" or left not in join_columns or value.strip() not in join_columns:
            raise ValueError("Physical join equality is outside the SQL equivalence class")
        return set()
    return {(column["tablename"], column["attname"], tree["operator"], float(value))}


def scoped_cardinality(ensemble, query, tables, seen_filters, memo):
    from ensemble_compilation.graph_representation import Query

    scope = Query(query.schema_graph)
    scope.table_set.update(tables)
    for key in sorted(query.relationship_set):
        rel = query.schema_graph.relationship_dictionary[key]
        if {rel.start, rel.end} <= tables:
            scope.add_join_condition(key)
    if len(scope.relationship_set) != len(tables) - 1:
        return None, "pg_unmodeled_join_graph"
    expected = set()
    for table, condition in query.conditions:
        if table not in tables:
            continue
        match = re.fullmatch(r"(\w+)([=<>])(\d+)", condition)
        if not match:
            raise ValueError(condition)
        col, operator, value = match.groups()
        # The published plan parser maps strict comparisons to inclusive tokens.
        # Compare its signature but send the original strict SQL to DeepDB.
        expected.add((table, col, {"<": "<=", ">": ">="}.get(operator, operator), float(value)))
        scope.add_where_condition(table, condition)
    if expected != seen_filters:
        return None, "pg_predicate_placement"
    key = (tuple(sorted(tables)), tuple(sorted(scope.relationship_set)), tuple(sorted(scope.conditions)))
    if key not in memo:
        value = ensemble.cardinality(scope, max_variants=1, exploit_overlapping=True)[2]
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid ensemble estimate for " + str(key))
        memo[key] = float(value)
    return memo[key], "deepdb_relation"


def estimate_plan(plan, stats, ensemble, query, ids, memo):
    records = []
    sql_edges = {tuple(sorted(edge.split(" = "))) for edge in query.relationship_set}
    plan_edges = {tuple(sorted(edge.split(" = "))) for edge in plan["join_conds"]}
    if sql_edges != plan_edges or not all("title.id" in edge for edge in sql_edges):
        raise ValueError("Expected the verified JOB-light title.id star joins")
    join_columns = {col for edge in sql_edges for col in edge}

    def visit(node, path):
        pp = node["plan_parameters"]
        op = pp["op_name"]
        kids = [visit(c, path + "/" + str(i)) for i, c in enumerate(node["children"])]
        tables = {stats["table_stats"][pp["table"]]["relname"]} if "table" in pp else set()
        filters = plan_filters(pp.get("filter_columns"), stats, join_columns)
        for child in kids:
            tables.update(child["tables"])
            filters.update(child["filters"])
        # A regular Hash or Seq Scan on an inner branch can be replicated
        # under Gather. Only the outer partial stream partitions a join.
        partial = op == "Parallel Seq Scan" or (
            op in {"Hash Join", "Nested Loop", "Hash"} and kids[0]["partial"])
        workers = pp.get("workers_planned", 0)
        if partial and not workers:
            raise ValueError("Partial stream has no planned workers")
        # Assumes planner-default leader participation, not observed workers.
        divisor = workers + max(0., 1 - .3 * workers) if partial else 1.
        pg = float(pp["est_card"])
        if op in {"Aggregate", "Partial Aggregate", "Finalize Aggregate"}:
            estimate, reason = pg, "pg_aggregate"
        elif op == "Gather" and node["children"][0]["plan_parameters"]["op_name"] == "Partial Aggregate":
            estimate, reason = pg, "pg_gather_partial_aggregate"
        elif op in {"Index Only Scan", "Index Scan"}:
            estimate, reason = pg, "pg_parameterized_index"
        elif op == "Hash":
            estimate, reason = kids[0]["card"], "copy_hash_input"
        elif op in {"Gather", "Seq Scan", "Parallel Seq Scan", "Hash Join", "Nested Loop"}:
            logical, reason = scoped_cardinality(ensemble, query, tables, filters, memo)
            estimate = pg if logical is None else logical / divisor
        else:
            raise ValueError("Unsupported operator " + op)
        product = math.prod(kid["card"] for kid in kids)
        records.append(dict(ids, node_path=path, op_name=op, tables=",".join(sorted(tables)),
                            provenance=reason, parallel_divisor=divisor, pg_est_card=pg,
                            dd_est_card=estimate, dd_est_children_card=product))
        return dict(tables=tables, filters=filters, partial=partial, card=estimate)

    root = visit(plan, "root")
    if root["tables"] != query.table_set:
        raise ValueError("Plan and SQL table sets disagree")
    return sorted(records, key=lambda r: r["node_path"])


def check_identities(mappings):
    alignment = sorted([int(r["plan_index"]), int(r["query_id"]), r["sql_sha256"], r["plan_sha256"]]
                       for r in mappings)
    encoded = json.dumps(alignment, separators=(",", ":")).encode("ascii")
    if hashlib.sha256(encoded).hexdigest() != IDENTITY_HASH:
        raise ValueError("Query identity mapping differs from the independently replayed SQL-plan pairs")


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deepdb", type=Path, default=project.parent / "Deep DB")
    parser.add_argument("--zeroshot", type=Path, default=project.parent / "ZeroShot")
    parser.add_argument("--results", type=Path, default=project / "results")
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "1":
        parser.error("Set PYTHONHASHSEED=1 to reproduce the ensemble tie-breaking.")
    sys.path.insert(0, str((args.deepdb / "code").resolve()))
    import numpy as np
    from ensemble_compilation.spn_ensemble import read_ensemble
    from evaluation.utils import parse_query
    from full_factor_cache import model_aware_factor_cache

    random.seed(1)
    np.random.seed(1)
    model = args.deepdb / "output/models/ensemble_relationships_imdb-light_1000000.pkl"
    plans = args.zeroshot / "data/runs/parsed_plans/imdb/job-light_c8220.json"
    if digest(model) != MODEL_HASH or digest(plans) != PLAN_HASH:
        raise ValueError("Unexpected model or plan bytes")
    run = json.loads(plans.read_text(encoding="utf-8"))
    ensemble = read_ensemble(str(model), build_reverse_dict=True)
    sql_file = args.deepdb / "code/benchmarks/job-light/sql/job_light_queries.sql"
    if digest(sql_file) != SQL_HASH:
        raise ValueError("Unexpected SQL workload bytes")
    sql = sql_file.read_text(encoding="utf-8").splitlines()
    with (args.results / "joblight_bridge.csv").open(encoding="utf-8") as stream:
        mappings = list(csv.DictReader(stream))
    if sorted(int(r["plan_index"]) for r in mappings) != list(range(50)) or len(sql) != 70:
        raise ValueError("Missing JOB-light identities")
    check_identities(mappings)
    memo, rows = {}, []
    with model_aware_factor_cache():
        for row in mappings:
            idx, qid = int(row["plan_index"]), int(row["query_id"])
            query = parse_query(sql[qid], ensemble.schema_graph)
            rows.extend(estimate_plan(run["parsed_plans"][idx], run["database_stats"], ensemble,
                                      query, dict(plan_index=idx, query_id=qid), memo))
    target = args.results / "operator_cards.csv"
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    # Independent tree-product and node coverage checks from serialized values.
    with target.open(encoding="utf-8") as stream:
        stored = {(int(r["plan_index"]), r["node_path"]): r for r in csv.DictReader(stream)}
    visited = set()
    def verify(node, index, path):
        key = index, path
        r = stored[key]
        values = [verify(child, index, path + "/" + str(i)) for i, child in enumerate(node["children"])]
        if r["op_name"] != node["plan_parameters"]["op_name"] or float(r["dd_est_children_card"]) != math.prod(values):
            raise ValueError("Node/children mismatch at " + repr(key))
        visited.add(key)
        return float(r["dd_est_card"])
    for index, plan in enumerate(run["parsed_plans"]):
        verify(plan, index, "root")
    if visited != set(stored) or len(visited) != len(rows):
        raise ValueError("Unexpected node keys")
    # Compare the full logical join (restore the planner's partition divisor)
    # to frozen independently scored cardinalities, after generating all inputs.
    verified_serial, verified_full = 0, 0
    for mapping in mappings:
        idx = int(mapping["plan_index"])
        full_joins = [r for r in rows if r["plan_index"] == idx and r["tables"] == mapping["tables"]
                      and r["op_name"] in {"Hash Join", "Nested Loop"}]
        if len(full_joins) != 1:
            raise ValueError("Expected one full join")
        join = full_joins[0]
        reference = float(mapping["local_deepdb_cardinality"])
        if not math.isclose(join["dd_est_card"] * join["parallel_divisor"], reference, rel_tol=1e-10):
            raise ValueError("Full logical join estimate differs from the independent DeepDB record")
        verified_full += 1
        if mapping["intervention_eligible"] == "1":
            if join["node_path"] != "root/0" or join["parallel_divisor"] != 1:
                raise ValueError("Expected the serial top join")
            verified_serial += 1
    if (verified_serial, verified_full) != (21, 50):
        raise ValueError("Unexpected full-join replay coverage")
    audit = dict(plans=len(mappings), nodes=len(rows), unique_subqueries=len(memo),
                 provenance=dict(Counter(r["provenance"] for r in rows)), model_sha256=MODEL_HASH,
                 parsed_plans_sha256=PLAN_HASH, sql_sha256=digest(sql_file), operator_cards_sha256=digest(target),
                 identity_tuple_sha256=IDENTITY_HASH, full_query_predictions_verified=verified_full,
                 serial_top_join_predictions_verified=verified_serial,
                 parallel_row_scaling="Planner default leader participation, planned workers only",
                 full_node_coverage_and_children_products_verified=True)
    (args.results / "operator_card_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
