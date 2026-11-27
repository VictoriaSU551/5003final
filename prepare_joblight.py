"""Rebuild SQL and plan identity, input features, and cardinality diagnostics.

Run with the published ZeroShot reproduction environment. The original
checkouts are inputs and the plan-audit SQLite database stays in memory.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import zipfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sql_key(sql):
    """Canonicalize the restricted, numeric JOB-light COUNT query grammar."""
    match = re.fullmatch(r"SELECT COUNT\(\*\) FROM (.+?) WHERE (.+?);", sql.strip())
    require(match, f"Unexpected JOB-light syntax: {sql}")
    tables, where = match.groups()
    aliases = {}
    for spec in tables.split(","):
        words = spec.strip().split()
        require(len(words) in (1, 2) and all(re.fullmatch(r"\w+", w) for w in words), spec)
        require(words[-1] not in aliases, "Duplicate alias")
        aliases[words[-1]] = words[0]
    require(len(set(aliases.values())) == len(aliases), "Self-join outside JOB-light scope")
    conditions = re.sub(r"(\w+)\.", lambda m: aliases[m[1]] + ".", where).split(" AND ")
    for condition in conditions:
        require(re.fullmatch(r"\w+\.\w+(?:=|>|<)(?:\d+|\w+\.\w+)", condition), condition)
    return tuple(sorted(aliases.values())), tuple(sorted(conditions))


def keyed(rows):
    result = {sql_key(r["query"]): r for r in rows}
    require(len(result) == len(rows) == 70, "Expected 70 unique exact workloads")
    return result


def q_error(estimate, actual):
    require(min(estimate, actual) > 0 and math.isfinite(estimate), "Invalid cardinality")
    return max(estimate / actual, actual / estimate)


def percentile(values, p):
    seq = sorted(values)
    pos = (len(seq) - 1) * p
    left = math.floor(pos)
    return seq[left] + (seq[math.ceil(pos)] - seq[left]) * (pos - left)


def prepare(zero, deep, output):
    sys.path.insert(0, str(zero.resolve()))
    import query_identity_audit as audit

    relationship = deep / "output/results/job_light_1000000.csv"
    postgres = deep / "output/full/results/postgres_job_light.csv"
    proxy = deep / "output/full/evaluation_v3/paper_proxy_joblight_rdc_n10000000_b0p5/job_light.csv"
    method_files = {"local_deepdb_cardinality": relationship,
                    "local_pg_cardinality": postgres, "rdc10m_cardinality": proxy}
    canonical_lf_hashes = {
        "local_deepdb_cardinality": "3e3d3fe07d078fdc883b3789591810d5b8ed2cecfb57d2a60a662f155e54717d",
        "local_pg_cardinality": "136911b47f68368385b11e5038ac2a335190a067d52a64ef59a3426e4a93b1bc",
        "rdc10m_cardinality": "31ae582038311d9fc0570aff2230b1887eba623e296915304df64f30248ee3bd",
    }
    for name, path in method_files.items():
        content = path.read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(content).hexdigest() == canonical_lf_hashes[name], f"Source estimate table changed for {name}")
    method_rows = {name: keyed(read_csv(path)) for name, path in method_files.items()}
    workload = Path("imdb/job-light_c8220.json")
    manifest = json.loads((zero / "data/manifest.json").read_text(encoding="utf-8"))
    paths, hashes = {}, {}
    for kind in ["parsed_plans", "deepdb_augmented"]:
        relative = Path(kind) / workload
        path = zero / "data/runs" / relative
        paths[kind] = path
        hashes[str(path)] = manifest[kind]["files"][relative.as_posix()]
    db = audit.open_index(":memory:")
    with zipfile.ZipFile(zero / "data/raw.zip") as archive:
        with archive.open("raw/" + workload.as_posix()) as member:
            report = audit.audit_scale(db, 1, member, paths["parsed_plans"],
                                       paths["deepdb_augmented"], hashes)
    plans = json.loads(paths["deepdb_augmented"].read_text(encoding="utf-8"))["parsed_plans"]
    require(report["mapped_queries"] == len(plans) == 50, "Unexpected parser coverage")
    query_rows = list(db.execute("""
        SELECT r.raw_locator, r.sql, r.query_json, r.reason, r.sql_sha256,
               m.parsed_row, m.plan_sha256 FROM raw_queries r
        LEFT JOIN mappings m USING (scale, raw_locator) ORDER BY r.raw_locator
    """))
    db.close()
    keys = [sql_key(row["sql"]) for row in query_rows]
    require(len(set(keys)) == len(keys) == 70, "Ambiguous raw SQL identities")
    require(all(set(rows) == set(keys) for rows in method_rows.values()), "SQL populations differ")
    bridge, all_rows = [], []
    for row, key in zip(query_rows, keys):
        source = method_rows["local_deepdb_cardinality"][key]
        truth, query_id = int(source["cardinality_true"]), int(source["query_no"])
        record = dict(query_id=query_id, raw_index=row["raw_locator"], plan_index=row["parsed_row"],
                      sql_sha256=row["sql_sha256"], table_count=len(key[0]), tables=",".join(key[0]),
                      true_cardinality=truth)
        for name, rows in method_rows.items():
            r = rows[key]
            require(int(r["cardinality_true"]) == truth and int(r["query_no"]) == query_id,
                    "Cross-source count or query ID mismatch")
            record[name] = float(r["cardinality_predict"])
            record[name + "_qerror"] = q_error(record[name], truth)
        record["parser_skip_reason"] = row["reason"] or ""
        record["runtime_ms"] = None
        record["intervention_eligible"] = 0
        if row["parsed_row"] is not None:
            plan = plans[row["parsed_row"]]
            require(len(plan["children"]) == 1, "Unexpected count root degree")
            root = plan["plan_parameters"]
            child = plan["children"][0]["plan_parameters"]
            record["runtime_ms"] = plan["plan_runtime"]
            eligible = (root["op_name"], child["op_name"]) == ("Aggregate", "Hash Join")
            if eligible:
                raw_tree = json.loads(row["query_json"])["analyze_plans"][0]
                first_child = next(line[0].strip() for line in raw_tree if line[0].strip().startswith("->"))
                require(re.match(r"->\s+Hash Join\s+\(cost=", first_child)
                        and re.search(rf" rows={truth} loops=1\)$", first_child)
                        and child["workers_planned"] == 0 and child["act_card"] == truth,
                        f"Query {query_id} serial join rows differ from independent COUNT")
                record["intervention_eligible"] = 1
            bridge.append(dict(record, root_op=root["op_name"], child_op=child["op_name"],
                               child_act_rows=child["act_card"], plan_sha256=row["plan_sha256"]))
        all_rows.append(record)
    require(sum(r["intervention_eligible"] for r in bridge) == 21, "Unexpected eligible count")
    output.mkdir(parents=True, exist_ok=True)
    bridge.sort(key=lambda r: r["plan_index"])
    write_rows(output / "joblight_bridge.csv", bridge)
    write_rows(output / "joblight_cardinalities.csv", all_rows)
    tails = []
    for name in method_rows:
        for rank, r in enumerate(sorted(all_rows, key=lambda r: -r[name + "_qerror"])[:5], 1):
            tails.append(dict(estimator=name, rank=rank, query_id=r["query_id"], tables=r["tables"],
                              prediction=r[name], actual=r["true_cardinality"], q_error=r[name + "_qerror"],
                              direction="over" if r[name] > r["true_cardinality"] else "under",
                              plan_index=r["plan_index"], intervention_eligible=r["intervention_eligible"],
                              sql=query_rows[r["raw_index"]]["sql"]))
    write_rows(output / "joblight_cardinality_tail.csv", tails)
    summary = dict(raw_queries=len(all_rows), accepted_plans=len(bridge), eligible_serial_joins=21,
                   excluded_by_parser=report["skip_conditions"], raw_member_sha256=report["raw_member_sha256"],
                   input_sha256={p.relative_to(deep).as_posix(): audit.sha256(p) for p in method_files.values()},
                   operator_check="Every eligible direct serial Hash Join executed once and its actual rows equal the independent count.",
                   metrics={})
    summary["input_sha256"].update({p.relative_to(zero).as_posix(): hashes[str(p)] for p in paths.values()})
    for name in method_rows:
        errors = [r[name + "_qerror"] for r in all_rows]
        summary["metrics"][name] = dict(median=percentile(errors, .5), p95=percentile(errors, .95),
                                        maximum=max(errors))
    (output / "joblight_identity_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--zeroshot", type=Path, default=root.parent / "ZeroShot")
    cli.add_argument("--deepdb", type=Path, default=root.parent / "Deep DB")
    cli.add_argument("--output", type=Path, default=root / "results")
    args = cli.parse_args()
    prepare(args.zeroshot, args.deepdb, args.output)
