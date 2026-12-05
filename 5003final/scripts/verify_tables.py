"""Recompute the public numerical exhibits with the Python standard library."""
import csv
import json
import math
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, median, quantiles

RESULTS = Path(__file__).resolve().parents[1] / "results"


def rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(a, b):
    require(math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-10), f"Mismatch {a} / {b}")


def error(row, truth, guess):
    y, f = float(row[truth]), float(row[guess])
    require(min(y, f) > 0 and math.isfinite(y+f), "Invalid prediction")
    return math.exp(abs(math.log(f/y)))


def metrics(q):
    return median(q), quantiles(q, n=100, method="inclusive")[94], max(q)


def verify_local(cards):
    clock = {int(r["query_id"]): r for r in rows("local_pg_observations.csv")}
    require(set(clock)==set(range(70)), "Local timing dispositions missing")
    for r in cards:
        obs=clock[int(r["query_id"])]
        require(obs["sql_sha256"]==r["sql_sha256"], "Local SQL hash differs")
        require((obs["status"]=="measured")==bool(obs["runtime_ms"]), "Timing status mismatch")
        require(obs["status"] in {"measured","error","timeout"}, "Unfinished local timing")
    timed = {i for i,r in clock.items() if r["status"]=="measured"}
    for prefix, groups in [("local_runtime", 5),("local_terminal",9)]:
        name = prefix+"_predictions.csv"
        records = rows(name)
        summary = json.loads((RESULTS/(prefix+"_summary.json")).read_bytes())
        require(sha256((RESULTS/name).read_bytes()).hexdigest()==summary["predictions_sha256"], "Local prediction bytes differ")
        by_group=defaultdict(dict)
        for r in records:
            by_group[r["model_training_cards"],r["input_cards"],r["seed"]][int(r["query_id"])]=float(r["predicted_s"])
        require(len(records)==groups*70 and len(by_group)==groups and all(set(g)==set(clock) for g in by_group.values()), "Incomplete local predictions")
        saved=rows(prefix+"_metrics.csv")
        require(len(saved)==groups,"Missing local metric")
        for r in saved:
            preds=by_group[r["model_training_cards"],r["input_cards"],r["seed"]]
            ratios=[preds[i]/(float(clock[i]["runtime_ms"])/1000) for i in timed]
            q=[max(x,1/x) for x in ratios]
            same(len(q),r["queries"])
            for v,k in zip(metrics(q),("median_q","p95_q","max_q")):
                same(v,r[k])
            same(median(ratios),r["median_predicted_over_actual"])
    print(f"Verified local timing dispositions for 70 SQL and both evaluation tables on {len(timed)} measured queries.")


def main():
    cards = rows("joblight_cardinalities.csv")
    require(len(cards) == len({r["sql_sha256"] for r in cards}) == 70, "SQL population changed")
    identity = json.loads((RESULTS / "joblight_identity_summary.json").read_bytes())
    for name, stats in identity["metrics"].items():
        q = [error(r, "true_cardinality", name) for r in cards]
        for v, r in zip(q, cards):
            same(v, r[name+"_qerror"])
        for val, key in zip(metrics(q), ("median", "p95", "maximum")):
            same(val, stats[key])
    plans = {int(r["plan_index"]): r for r in cards if r["plan_index"] != ""}
    require(set(plans)==set(range(50)), "Plan population changed")
    preds = rows("runtime_predictions.csv")
    scores = defaultdict(dict)
    for r in preds:
        i = int(r["plan_index"])
        require(math.isclose(float(r["measured_s"])*1000, float(plans[i]["runtime_ms"]), rel_tol=1e-6), "Plan mismatch")
        scores[r["mode"],int(r["seed"])][i] = error(r, "measured_s", "predicted_s")
    require(len(preds) == 400 and len(scores) == 8 and all(set(d)==set(plans) for d in scores.values()), "Bad seed coverage")
    for row in rows("runtime_summary.csv"):
        groups = [metrics(scores[row["mode"],int(s)].values()) for s in row["seeds"].split(",")]
        for v,k in zip(map(mean,zip(*groups)), ("avg_seed_median","avg_seed_p95","avg_seed_max")):
            same(v,row[k])
    for row in rows("runtime_paired.csv"):
        seeds = list(map(int, row["common_seeds"].split(",")))
        ratios = [math.prod(scores[row["mode"],s][i]/scores[row["baseline"],s][i] for s in seeds)**(1/len(seeds)) for i in plans]
        same(sum(x < 1 for x in ratios), row["improved"])
        same(sum(x == 1 for x in ratios), row["tied"])
        same(sum(x > 1 for x in ratios), row["worse"])
        same(math.exp(mean(math.log(x) for x in ratios)),row["geom_mean_q_ratio"])
    terminal = rows("bridge_runtime_predictions.csv")
    eligible = {i for i,r in plans.items() if int(r["intervention_eligible"])}
    observed = {(int(r["seed"]),int(r["plan_index"])) for r in terminal}
    require(len(eligible) == 21 and len(terminal)==len(observed)==63
            and observed=={(s,i) for s in range(3) for i in eligible}, "Invalid intervention population")
    for r in terminal:
        p=plans[int(r["plan_index"])]
        require(r["query_id"]==p["query_id"], "SQL population mismatch")
        same(r["join_local_rows"],p["local_deepdb_cardinality"])
        same(float(r["runtime_s"])*1000,p["runtime_ms"])
    for row in rows("bridge_runtime_metrics.csv"):
        g = [error(r, "runtime_s", row["condition"]+"_s") for r in terminal if r["seed"]==row["seed"]]
        for v,k in zip(metrics(g), ("median_q","p95_q","max_q")):
            same(v,row[k])
    op_rows = rows("operator_cards.csv")
    op = {(int(r["plan_index"]),r["node_path"]):r for r in op_rows}
    require(len(op)==len(op_rows)==541 and {i for i,_ in op}==set(plans), "Operator identity mismatch")
    children = defaultdict(list)
    for (i,path),r in op.items():
        require(r["query_id"]==plans[i]["query_id"], "Wrong SQL for operator")
        if path!="root":
            parent = i,path.rsplit("/",1)[0]
            require(parent in op, "Orphan operator")
            children[parent].append(float(r["dd_est_card"]))
    for key,r in op.items():
        same(math.prod(children[key]),r["dd_est_children_card"])
    pred = rows("operator_runtime_predictions.csv")
    observed = {(int(r["seed"]),int(r["plan_index"])) for r in pred}
    require(len(pred)==150 and observed=={(s,i) for s in range(3) for i in plans}, "Operator run coverage")
    deltas = defaultdict(list)
    for r in pred:
        i = int(r["plan_index"])
        require(r["query_id"]==plans[i]["query_id"], "Operator prediction ID mismatch")
        same(float(r["runtime_s"])*1000,plans[i]["runtime_ms"])
        deltas[i].append(math.log(error(r,"runtime_s","log_midpoint_s")/error(r,"runtime_s","pg_s")))
    detail=rows("operator_runtime_metrics.csv")
    require(len(detail)==12 and len({(r["seed"],r["condition"]) for r in detail})==12, "Incomplete metric groups")
    for row in detail:
        q=[error(r,"runtime_s",row["condition"]+"_s") for r in pred if r["seed"]==row["seed"]]
        for v,k in zip(metrics(q), ("median_q","p95_q","max_q")):
            same(v,row[k])
    print("Verified 70 cardinalities, 400 archived runtime predictions, 63 terminal-join records,"
          " 541 operator annotations and 150 paired full-plan records.")
    print(f"Midpoint vs PG: {sum(mean(v)<0 for v in deltas.values())}/50 SQL improved across seeds;"
          f" geometric mean paired Q ratio {math.exp(mean(mean(v) for v in deltas.values())):.6f}.")
    verify_local(cards)


if __name__ == "__main__":
    main()
