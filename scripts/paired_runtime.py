"""Extract held-out JOB-light rows and score matching modes/seeds with Python 3.10+."""
import argparse
import ast
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
MODES = {"postgres": (0, 1), "deepdb": (0, 1, 2), "exact": (0, 1, 2)}


def quantile(values, p):
    values = sorted(values)
    h = (len(values) - 1) * p
    i = math.floor(h)
    return values[i] + (h - i) * (values[math.ceil(h)] - values[i])


def qerror(truth, estimate):
    if not all(math.isfinite(x) and x > 0 for x in (truth, estimate)):
        raise ValueError("Expected positive finite runtime")
    return max(estimate / truth, truth / estimate)


def load_job(zero, mode, seed):
    job_id = f"imdb_{mode}_s{seed}"
    directory = zero / "output/full_reproduction/jobs" / job_id
    receipt = json.loads((directory / "verification.json").read_bytes())
    def verified_bytes(name):
        data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != receipt["artifacts"][name]:
            raise ValueError(f"{job_id} / {name} failed receipt check")
        return data
    job = json.loads(verified_bytes("binding.json"))["job"]
    if not (receipt["status"] == "VERIFIED" and receipt["job_id"] == job_id
            and receipt["checkpoint_reload_matches"] and receipt["metrics_independently_verified"]
            and job["held_out_database"] == "imdb" and "imdb" not in job["train_databases"]
            and len(set(job["train_databases"])) == 19 and job["mode"] == mode and job["seed"] == seed):
        raise ValueError(f"Unverified configuration {job_id}")
    name = "test_model_job-light_c8220.csv"
    [row] = csv.DictReader(io.StringIO(verified_bytes(name).decode()))
    indices, labels, preds = (ast.literal_eval(row[k]) for k in ("val_sample_idxs","val_labels","val_preds"))
    if sorted(indices) != list(range(50)) or len(labels) != 50 or len(preds) != 50:
        raise ValueError(f"Unexpected sample index {job_id}")
    errors = [qerror(y, f) for y, f in zip(labels, preds)]
    metrics = receipt["test_results"]["job-light_c8220"]
    for result, key in [(median(errors),"median_q_error"),(quantile(errors,.95),"p95_q_error"),(max(errors),"max_q_error")]:
        if not math.isclose(result, metrics[key], rel_tol=1e-6):
            raise ValueError(f"Published statistic differs in {job_id}")
    return {i:(y, f) for i, y, f in zip(indices, labels, preds)}


def extract(zero):
    plans = json.loads((zero / "data/runs/deepdb_augmented/imdb/job-light_c8220.json").read_bytes())["parsed_plans"]
    if len(plans) != 50:
        raise ValueError("Unexpected plan count")
    result = []
    for mode, seeds in MODES.items():
        for seed in seeds:
            sample = load_job(zero, mode, seed)
            for i, plan in enumerate(plans):
                y, f = sample[i]
                if not math.isclose(plan["plan_runtime"]/1000, y, rel_tol=1e-6):
                    raise ValueError(f"Misaligned runtime label at index {i}")
                result.append(dict(plan_index=i, mode=mode, seed=seed, measured_s=y, predicted_s=f))
    return result


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = {}
    labels = {}
    for row in rows:
        i, mode, seed = int(row["plan_index"]), row["mode"], int(row["seed"])
        y, pred = float(row["measured_s"]), float(row["predicted_s"])
        group = groups.setdefault((mode, seed), {})
        if i in group or labels.setdefault(i, y) != y:
            raise ValueError("Duplicate or mismatched paired record")
        group[i] = qerror(y, pred)
    if set(groups) != {(m,s) for m, seeds in MODES.items() for s in seeds} or any(set(g)!=set(range(50)) for g in groups.values()):
        raise ValueError("Incomplete comparison")
    summary = []
    for mode, all_seeds in MODES.items():
        for seeds in ([(0,1), all_seeds] if len(all_seeds)==3 else [all_seeds]):
            scores = [list(groups[mode,s].values()) for s in seeds]
            summary.append(dict(mode=mode, seeds=",".join(map(str,seeds)), queries=50,
                                avg_seed_median=mean(median(v) for v in scores),
                                avg_seed_p95=mean(quantile(v,.95) for v in scores),
                                avg_seed_max=mean(max(v) for v in scores)))
    comparison = []
    for mode, baseline, seeds in [("deepdb","postgres",(0,1)),("exact","postgres",(0,1)),("exact","deepdb",(0,1,2))]:
        # Treat a SQL as the unit. Geometric mean Q across common seeds.
        delta = [mean(math.log(groups[mode,s][i]/groups[baseline,s][i]) for s in seeds) for i in sorted(labels)]
        comparison.append(dict(mode=mode, baseline=baseline, common_seeds=",".join(map(str,seeds)),
                               queries=len(delta), improved=sum(d<0 for d in delta), tied=sum(d==0 for d in delta),
                               worse=sum(d>0 for d in delta), geom_mean_q_ratio=math.exp(mean(delta))))
    return summary, comparison


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zero", type=Path, help="extract verified local predictions from a ZeroShot checkout")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    table = args.results / "runtime_predictions.csv"
    if args.zero:
        write_csv(table, extract(args.zero))
    with table.open(encoding="utf-8") as file:
        summary, comparison = summarize(csv.DictReader(file))
    write_csv(args.results / "runtime_summary.csv", summary)
    write_csv(args.results / "runtime_paired.csv", comparison)


if __name__ == "__main__":
    main()
