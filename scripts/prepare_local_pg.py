"""Prepare estimated-only ZeroShot plans and separately export local execution timings."""
import argparse
from collections import Counter
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import zipfile


def export_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def early_snapshot(raw, deep, zero, project):
    """Optional ahead-of-time snapshot on the already-running owned read-only server."""
    import psycopg2
    with zipfile.ZipFile(zero / "data/raw.zip") as archive:
        workload = json.loads(archive.read("raw/imdb/job-light_c8220.json"))["query_list"]
    with (project / "results/joblight_cardinalities.csv").open(encoding="utf-8") as handle:
        mapping = {row["sql_sha256"]: int(row["query_id"]) for row in csv.DictReader(handle)}
    queries = {mapping[hashlib.sha256(q["sql"].encode()).hexdigest()]: q["sql"] for q in workload}
    expected_cluster = (deep / "data/postgresql/cluster").resolve()
    conn = psycopg2.connect(host="127.0.0.1", port=55432, user="postgres", dbname="deepdb_job",
                            sslmode="disable", connect_timeout=5)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT current_setting('data_directory'),current_setting('transaction_read_only'),"
                        "current_setting('max_parallel_workers_per_gather'),current_setting('server_version_num')")
            directory, safety, workers, version = cur.fetchone()
            if Path(directory).resolve() != expected_cluster or (safety, workers, version) != ("on", "0", "110005"):
                raise ValueError("Snapshot server identity mismatch")
            snapshots = []
            for i in range(70):
                cur.execute("EXPLAIN VERBOSE " + queries[i])
                snapshots.append(dict(query_id=i, sql=queries[i], verbose_plan=cur.fetchall()))
    finally:
        conn.close()
    (raw / "estimated_snapshot.json").write_text(json.dumps(snapshots), encoding="utf-8")


def prepare(raw, zero, output, use_snapshot, bridge=None):
    sys.path.insert(0, str(zero.resolve()))
    from query_identity_audit import FLAGS, namespace, plain
    from cross_db_benchmark.benchmark_tools.postgres.parse_plan import parse_plans
    results = {row["query_id"]: row for row in (read_json(p) for p in sorted(raw.glob("q[0-9][0-9].json")))}
    if use_snapshot:
        inputs = read_json(raw / "estimated_snapshot.json")
    else:
        if set(results) != set(range(70)):
            raise ValueError(f"Need all 70 captured query dispositions; got {len(results)}")
        inputs = [results[i] for i in range(70)]
    require_indices = [r["query_id"] for r in inputs]
    if require_indices != list(range(70)):
        raise ValueError("Invalid or duplicate SQL identities")
    if (raw / "estimated_snapshot.json").exists():
        for snapshot in read_json(raw / "estimated_snapshot.json"):
            completed = results.get(snapshot["query_id"])
            if completed and any(snapshot[k] != completed[k] for k in ("sql", "verbose_plan")):
                raise ValueError("Ahead-of-time plan differs from timed plan")
    queries = [{"sql": r["sql"], "verbose_plan": r["verbose_plan"]} for r in inputs]
    document = namespace(dict(query_list=queries, database_stats=read_json(raw/"db_stats.json"), run_kwargs={}))
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        parsed, _ = parse_plans(document, **dict(FLAGS, explain_only=True))
    plans = plain(parsed)
    if len(plans["parsed_plans"]) != 70:
        raise ValueError("An estimated-only plan is missing")
    (raw / "local_pg_estimated_plans.json").write_text(json.dumps(plans), encoding="utf-8")
    if not use_snapshot and bridge is None:
        raise ValueError("Missing cardinality and public-plan membership table")
    benchmarks = {}
    if bridge:
        with bridge.open(encoding="utf-8") as handle:
            benchmarks = {int(r["query_id"]): r for r in csv.DictReader(handle)}
    matched_archived_pg_rows = 0
    rows = []
    actual_matches = 0
    for r in inputs:
        qid = r["query_id"]
        if benchmarks:
            final_join = plans["parsed_plans"][qid]["children"][0]["plan_parameters"]
            if float(benchmarks[qid]["local_pg_cardinality"]) == final_join["est_card"]:
                matched_archived_pg_rows += 1
        measured = results.get(qid)
        runtime, status = None, "pending"
        if measured:
            status = "timeout" if measured["timeout"] else "error"
            if measured["analyze_plans"]:
                text = measured["analyze_plans"][0][-1][0]
                runtime = float(re.fullmatch(r"Execution Time: (\d+(?:\.\d+)?) ms", text, re.I)[1])
                status = "measured"
                if benchmarks:
                    target = int(benchmarks[qid]["true_cardinality"])
                    child = next(line[0].strip() for line in measured["analyze_plans"][0]
                                 if line[0].strip().startswith("->"))
                    if not re.fullmatch(r"->\s+(?:Hash Join|Nested Loop)\s+\(cost=.*"
                                        + rf" rows={target} loops=1\)", child):
                        raise ValueError(f"Local query {qid} join output did not reproduce the known count")
                    actual_matches += 1
        rows.append(dict(query_id=qid, plan_index=qid, runtime_ms=runtime, status=status,
                         sql_sha256=hashlib.sha256(r["sql"].encode()).hexdigest(),
                         timed_order=None if not measured else measured["sequence"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    export_csv(output, rows)
    export_csv(raw / "local_plan_index.csv", [{k: r[k] for k in ("plan_index", "query_id", "sql_sha256")}
                                              for r in rows])
    if not use_snapshot:
        counts = Counter(r["status"] for r in rows)
        subgroups = {}
        for row in rows:
            subgroup = "official_plan_present" if benchmarks[row["query_id"]]["plan_index"] else "official_plan_absent"
            subgroups.setdefault(subgroup, Counter())[row["status"]] += 1
        plan_file = raw / "local_pg_estimated_plans.json"
        summary = dict(settings=read_json(raw / "settings.json"), queries=70,
                       outcomes=counts, by_official_plan_membership=subgroups,
                       final_join_pg_estimates_matching_archived_pg=matched_archived_pg_rows,
                       completed_join_counts_matched=actual_matches, label="PostgreSQL Execution Time (ms)",
                       censored="The timeout applies to the whole statement, including planning and instrumentation.",
                       input_mode="Pre-execution EXPLAIN VERBOSE only; true runtime kept in separate CSV",
                       plan_sha256=hashlib.sha256(plan_file.read_bytes()).hexdigest(),
                       observations_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                       local_plan_shapes=Counter(p["children"][0]["plan_parameters"]["op_name"]
                                                 for p in plans["parsed_plans"]))
        (output.parent / "local_pg_protocol.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("70 estimated plans parsed. Timed dispositions:", {s: sum(r["status"] == s for r in rows)
                                                            for s in sorted({r["status"] for r in rows})})


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deepdb", type=Path, default=project.parent / "Deep DB")
    parser.add_argument("--zeroshot", type=Path, default=project.parent / "ZeroShot")
    parser.add_argument("--bridge", type=Path, default=project / "results/joblight_cardinalities.csv")
    parser.add_argument("--capture-estimates", action="store_true",
                        help="Optional. Use the DeepDB psycopg2 environment while collection runs.")
    parser.add_argument("--use-snapshot", action="store_true",
                        help="Optional. Parse the early snapshot before the timed query sequence finishes.")
    opts = parser.parse_args()
    if opts.capture_estimates:
        early_snapshot(opts.raw, opts.deepdb, opts.zeroshot, project)
    else:
        prepare(opts.raw, opts.zeroshot, opts.output, opts.use_snapshot, opts.bridge)
