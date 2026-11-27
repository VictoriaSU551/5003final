"""Time the 70 JOB-light SQL statements against an existing Windows PG 11.5 cluster.

Uses psycopg2. Requires an offline DeepDB cluster; never imports data or indexes.
Raw plans stay in a separate evidence directory supplied by the caller.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import socket
import subprocess
import time
import zipfile

import psycopg2


def dump(path, value):
    temp = path.with_suffix(".next")
    temp.write_text(json.dumps(value, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def records(cursor):
    return [dict(zip([d[0] for d in cursor.description], row)) for row in cursor.fetchall()]


def run(deep, zero, dest, bridge, timeout_ms):
    cluster = (deep / "data/postgresql/cluster").resolve()
    ctl = deep.resolve() / ".runtime/postgresql-11.5/pgsql/bin/pg_ctl.exe"
    if not ctl.is_file() or (cluster / "PG_VERSION").read_text().strip() != "11":
        raise ValueError("Existing DeepDB PostgreSQL 11 cluster required")
    if subprocess.run([str(ctl), "-D", str(cluster), "status"], capture_output=True).returncode != 3:
        raise ValueError("Cluster must be offline before launching an owned instance")
    port = 55432
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    dest.mkdir(parents=True, exist_ok=False)
    stdout_log = dest / "postgres.log"
    flags = (f"-p {port} -h 127.0.0.1 -c shared_buffers=256MB -c work_mem=64MB "
             "-c max_parallel_workers_per_gather=0 -c autovacuum=off "
             "-c default_transaction_read_only=on -c temp_file_limit=512MB")
    hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with zipfile.ZipFile(zero / "data/raw.zip") as archive:
        queries = json.loads(archive.read("raw/imdb/job-light_c8220.json"))["query_list"]
    with bridge.open(encoding="utf-8", newline="") as source:
        ids = {row["sql_sha256"]: int(row["query_id"]) for row in csv.DictReader(source)}
    order = list(range(70))
    random.Random(5003).shuffle(order)
    sql = {ids[hashlib.sha256(q["sql"].encode()).hexdigest()]: q["sql"] for q in queries}
    if set(sql) != set(order):
        raise ValueError("SQL population is incomplete")
    for text in sql.values():
        if not re.fullmatch(r"SELECT COUNT\(\*\) FROM [\w,]+ WHERE [\w. =<>]+;", text):
            raise ValueError("Unexpected SQL syntax")
    # The Windows postmaster can inherit anonymous pipe handles from pg_ctl.
    with (dest / "controller.log").open("wb") as controller:
        subprocess.run([str(ctl), "-D", str(cluster), "-l", str(stdout_log), "-o", flags, "-w", "start"],
                       stdout=controller, stderr=controller, stdin=subprocess.DEVNULL,
                       check=True, creationflags=hidden)
    owner = (cluster / "postmaster.pid").read_text().splitlines()[:3]
    try:
        conn = psycopg2.connect(host="127.0.0.1", port=port, user="postgres", dbname="deepdb_job",
                                sslmode="disable", connect_timeout=5)
        conn.autocommit = True
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT current_database(),current_setting('server_version_num'),inet_server_addr(),"
                            "inet_server_port(),current_setting('data_directory'),current_setting('transaction_read_only')")
                db, version, addr, active_port, data_dir, read_only = cur.fetchone()
                if (db, version, addr, active_port, Path(data_dir).resolve(), read_only) != (
                        "deepdb_job", "110005", "127.0.0.1", port, cluster, "on"):
                    raise ValueError("Wrong server identity")
                cur.execute("SELECT c.relname,c.reltuples,c.relpages FROM pg_class c "
                            "JOIN pg_namespace n ON n.oid=c.relnamespace "
                            "WHERE c.relkind='r' AND n.nspname='public' ORDER BY c.relname")
                tables = records(cur)
                expected = {"title", "movie_info", "movie_info_idx", "cast_info", "movie_companies", "movie_keyword"}
                if not expected.issubset({t["relname"] for t in tables}):
                    raise ValueError("Required IMDb relations absent")
                cur.execute("SELECT s.tablename,s.attname,s.null_frac,s.avg_width,s.n_distinct,s.correlation,c.data_type "
                            "FROM pg_stats s JOIN information_schema.columns c "
                            "ON (s.schemaname,s.tablename,s.attname)=(c.table_schema,c.table_name,c.column_name) "
                            "WHERE s.schemaname='public' ORDER BY s.tablename,c.ordinal_position")
                stats = dict(column_stats=records(cur), table_stats=tables)
                settings = dict(database=db, server_version_num=version, statement_timeout_ms=timeout_ms,
                                order_seed=5003, work_mem="64MB", max_parallel_workers_per_gather=0,
                                shared_buffers="256MB", temp_file_limit="512MB", repetitions=1,
                                cache="existing mixed cache; no forced eviction", collect="EXPLAIN ANALYZE (TEXT)")
                dump(dest / "db_stats.json", stats)
                dump(dest / "settings.json", settings)
                cur.execute("SET statement_timeout=%s", (timeout_ms,))
                for seq, qid in enumerate(order):
                    cur.execute("EXPLAIN VERBOSE " + sql[qid])
                    raw = dict(query_id=qid, sequence=seq, sql=sql[qid], verbose_plan=cur.fetchall(),
                               analyze_plans=[], timeout=False)
                    tick = time.monotonic()
                    try:
                        cur.execute("EXPLAIN ANALYZE " + sql[qid])
                        raw["analyze_plans"] = [cur.fetchall()]
                    except psycopg2.errors.QueryCanceled:
                        raw["timeout"] = True
                    except psycopg2.Error as exc:
                        raw["sqlstate"] = exc.pgcode
                    raw["client_seconds"] = time.monotonic() - tick
                    dump(dest / f"q{qid:02}.json", raw)
                    print(f"{seq + 1}/70 query={qid} timeout={raw['timeout']} seconds={raw['client_seconds']:.3f}", flush=True)
        finally:
            conn.close()
    finally:
        if (cluster / "postmaster.pid").read_text().splitlines()[:3] != owner:
            raise RuntimeError("Cluster owner changed; refusing to stop another server")
        subprocess.run([str(ctl), "-D", str(cluster), "-m", "fast", "-w", "stop"], check=True,
                       capture_output=True, creationflags=hidden)


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deepdb", type=Path, default=project.parent / "Deep DB")
    parser.add_argument("--zeroshot", type=Path, default=project.parent / "ZeroShot")
    parser.add_argument("--bridge", type=Path, default=project / "results/joblight_cardinalities.csv")
    parser.add_argument("--raw-output", required=True, type=Path)
    parser.add_argument("--timeout-ms", type=int, default=12000)
    args = parser.parse_args()
    if args.timeout_ms <= 0:
        raise ValueError("Specify a positive per-query time limit")
    run(args.deepdb, args.zeroshot, args.raw_output, args.bridge, args.timeout_ms)
