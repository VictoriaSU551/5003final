"""Frozen CPU inference for the IMDB JOB-light terminal-join experiment.

Run with the ZeroShot project's GPU-environment Python (CPU inference only).
Inputs are read from the two existing reproductions. There is no training step.
"""

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from copy import deepcopy
from pathlib import Path


HERE = Path(__file__).resolve().parent
PLAN = "data/runs/deepdb_augmented/imdb/job-light_c8220.json"
FEATURES = "PostgresDeepDBEstSystemCardDetail"
ARCHIVE = "test_model_job-light_c8220.csv"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def check_hash(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return actual


def terminal_join(plan):
    root = plan.plan_parameters
    if root.op_name != "Aggregate" or len(plan.children) != 1:
        return None
    child = plan.children[0].plan_parameters
    count_star = [(c.aggregation, c.columns) for c in root.output_columns] == [("COUNT", [])]
    if count_star and root.workers_planned == child.workers_planned == 0 and child.op_name == "Hash Join":
        return child
    return None


def set_postgres_cards(plan):
    params = plan.plan_parameters
    params.dd_est_card = params.est_card
    params.dd_est_children_card = params.est_children_card
    for child in plan.children:
        set_postgres_cards(child)


def prepare_plans(plans, mapping):
    indices = list(range(len(plans)))
    if sorted(mapping) != indices:
        raise ValueError("Plan identity map must cover the complete input")
    variants = {"official": plans, "pg": deepcopy(plans)}
    for plan in variants["pg"]:
        set_postgres_cards(plan)
    eligible = []
    for i, plan in enumerate(plans):
        row = mapping[i]
        if not math.isclose(plan.plan_runtime, float(row["runtime_ms"]), rel_tol=1e-9):
            raise ValueError(f"Plan {i} runtime identity check failed")
        child = terminal_join(plan)
        if bool(int(row["intervention_eligible"])) != (child is not None):
            raise ValueError(f"Plan {i} disagrees with the raw plan eligibility audit")
        if child is None:
            continue
        # An integrity assertion on the structural rule, never a selection by error.
        if child.act_card != int(row["true_cardinality"]) or child.dd_est_card != plan.plan_parameters.dd_est_children_card:
            raise ValueError(f"Plan {i} terminal cardinality identity failed")
        if not (math.isfinite(float(row["local_deepdb_cardinality"])) and float(row["local_deepdb_cardinality"]) > 0):
            raise ValueError(f"Plan {i} local estimate is invalid")
        eligible.append(i)
    if not eligible:
        raise ValueError("No eligible terminal joins")
    for source, name in (("official", "official_local"), ("pg", "pg_local"), ("pg", "pg_log_midpoint")):
        revised = deepcopy(variants[source])
        for i in eligible:
            cardinality = float(mapping[i]["local_deepdb_cardinality"])
            if name == "pg_log_midpoint":
                cardinality = math.sqrt(cardinality * terminal_join(revised[i]).est_card)
            terminal_join(revised[i]).dd_est_card = cardinality
            revised[i].plan_parameters.dd_est_children_card = cardinality
        variants[name] = revised
    return variants, eligible


def operator_plans(plans, mapping, path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    nodes = {(int(r["plan_index"]), r["node_path"]): r for r in rows}
    if len(nodes) != len(rows):
        raise ValueError("Duplicate operator identity")

    def assign(plan, fused_plan, index, node_path):
        entry = nodes.pop((index, node_path))
        if "query_id" in entry and int(entry["query_id"]) != int(mapping[index]["query_id"]):
            raise ValueError(f"SQL identity mismatch at plan {index}")
        if "op_name" in entry and entry["op_name"] != plan.plan_parameters.op_name:
            raise ValueError(f"Operator name mismatch at plan {index}, {node_path}")
        child_cards = [assign(child, fused_plan.children[i], index, f"{node_path}/{i}")
                       for i, child in enumerate(plan.children)]
        output = float(entry["dd_est_card"])
        children = float(entry["dd_est_children_card"])
        if (not math.isfinite(output) or output < 0 or not math.isfinite(children)
                or not math.isclose(children, math.prod(v[0] for v in child_cards), rel_tol=1e-10)):
            raise ValueError(f"Invalid operator cardinality at plan {index}, {node_path}")
        pg_card = plan.plan_parameters.est_card
        if not math.isfinite(pg_card) or pg_card < 0 or float(entry["pg_est_card"]) != pg_card:
            raise ValueError(f"PostgreSQL estimate identity mismatch at plan {index}, {node_path}")
        plan.plan_parameters.dd_est_card = output
        plan.plan_parameters.dd_est_children_card = children
        # Equal weights in log space. Apply at each node, then derive its child feature.
        fused_card = math.sqrt(pg_card * output)
        fused_plan.plan_parameters.dd_est_card = fused_card
        fused_plan.plan_parameters.dd_est_children_card = math.prod(v[1] for v in child_cards)
        return output, fused_card

    revised = deepcopy(plans)
    fused = deepcopy(plans)
    for i, plan in enumerate(revised):
        assign(plan, fused[i], i, "root")
    if nodes:
        raise ValueError("Extra operator inputs")
    return revised, fused, len(rows)


def build_model(config, stats, normalizer):
    from models.zero_shot_models.specific_models.postgres_zero_shot import PostgresZeroShotModel

    common = dict(p_dropout=config["p_dropout"], activation_class_name="LeakyReLU", activation_class_kwargs={},
                  norm_class_name="Identity", norm_class_kwargs={}, residual=config["residual"],
                  dropout=config["dropout"], activation=True, inplace=True)
    return PostgresZeroShotModel(
        device="cpu", hidden_dim=config["hidden_dim"], output_dim=1, feature_statistics=stats,
        plan_featurization_name=config["plan_featurization_name"], label_norm=normalizer,
        tree_layer_name=config["tree_layer_name"],
        tree_layer_kwargs=dict(common, width_factor=config["tree_layer_width_factor"],
                               n_layers=config["message_passing_layers"]),
        final_mlp_kwargs=dict(common, width_factor=config["final_width_factor"],
                              n_layers=config["final_layers"], loss_class_name="QLoss", loss_class_kwargs={}),
        node_type_kwargs=dict(common, width_factor=config["node_type_width_factor"],
                              n_layers=config["node_layers"], one_hot_embeddings=True,
                              max_emb_dim=config["max_emb_dim"], drop_whole_embeddings=False))


def predict(model, batch):
    import numpy as np
    import torch

    graph, features, _, indices = batch
    if list(indices) != list(range(len(indices))):
        raise ValueError("Unexpected query order")
    with torch.inference_mode():
        scaled = model((graph, features)).cpu().numpy()
    seconds = model.label_norm.inverse_transform(scaled).ravel()
    if not np.all(np.isfinite(seconds) & (seconds > 0)):
        raise ValueError("Nonpositive or nonfinite runtime prediction")
    return seconds.astype("float64")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verified_model(root, manifest, stats, mode, seed, feature_name, hashes):
    """Load the training-validation-best state after checking provenance and file digests."""
    import joblib
    import torch

    base = root / "output/full_reproduction"
    job_id = f"imdb_{mode}_s{seed}"
    run = base / "jobs" / job_id
    receipt = read_json(run / "verification.json")
    job = read_json(run / "binding.json")["job"]
    if (receipt["status"] != "VERIFIED" or not receipt["checkpoint_reload_matches"]
            or not receipt["metrics_independently_verified"] or receipt["job_id"] != job_id
            or not receipt["checkpoint"]["finished"] or receipt["manifest_sha256"] != manifest["binding_sha256"]
            or job != next(j for j in manifest["jobs"] if j["id"] == job_id)
            or job["held_out_database"] != "imdb" or "imdb" in job["train_databases"]
            or job["mode"] != mode or job["seed"] != seed or PLAN not in job["test_paths"]):
        raise ValueError(f"Unexpected training provenance in {job_id}")
    for name in ("binding.json", "model.pt", "model_label_norm.pkl", ARCHIVE):
        hashes[job_id + "/" + name] = check_hash(run / name, receipt["artifacts"][name])
    hashes["statistics/imdb"] = check_hash(base / "statistics/imdb/statistics.json", receipt["statistics_sha256"])
    config_path = job["config"]
    hashes[config_path] = check_hash(root / config_path, manifest["configs"][config_path])
    config = read_json(root / config_path)
    if config["plan_featurization_name"] != feature_name:
        raise ValueError("Unexpected feature schema")
    normalizer = joblib.load(run / "model_label_norm.pkl")
    model = build_model(config, stats, normalizer)
    checkpoint = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["val_median_q_error_50_best_model"], strict=True)
    model.eval()
    return model, run / ARCHIVE


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--zeroshot", type=Path, default=HERE.parent / "ZeroShot")
    args.add_argument("--bridge", type=Path, default=HERE / "results/joblight_bridge.csv")
    args.add_argument("--output", type=Path, default=HERE / "results")
    args.add_argument("--operator-cards", type=Path, help="Include complete per-operator cards for a 50-plan comparison")
    opts = args.parse_args()
    root = opts.zeroshot.resolve()
    sys.path.insert(0, str(root))
    import dgl
    import numpy as np
    import torch
    from full_reproduction import prediction_records
    from models.dataset.dataset_creation import read_workload_runs
    from models.dataset.plan_graph_batching.postgres_plan_batching import postgres_plan_collator

    torch.set_num_threads(1)
    dgl.utils.set_num_threads(1)
    base = root / "output/full_reproduction"
    manifest = read_json(base / "manifest.json")
    hashes = {PLAN: check_hash(root / PLAN, manifest["inputs"][PLAN]), "bridge_csv": digest(opts.bridge)}
    plans, db_stats = read_workload_runs([root / PLAN])
    with opts.bridge.open(encoding="utf-8-sig", newline="") as stream:
        bridge_rows = list(csv.DictReader(stream))
    mapping = {int(row["plan_index"]): row for row in bridge_rows}
    if len(mapping) != len(bridge_rows) or len({row["query_id"] for row in bridge_rows}) != len(bridge_rows):
        raise ValueError("Duplicate query identity")
    variants, eligible = prepare_plans(plans, mapping)
    terminal_conditions = tuple(variants)
    operator_count = None
    if opts.operator_cards:
        variants["local_operators"], variants["log_midpoint"], operator_count = operator_plans(plans, mapping, opts.operator_cards)
    stats_path = base / "statistics/imdb/statistics.json"
    stats = read_json(stats_path)
    batches = {
        key: postgres_plan_collator(list(enumerate(version)), feature_statistics=stats,
                                    db_statistics=db_stats, plan_featurization_name=FEATURES)
        for key, version in variants.items()
    }
    rows, per_seed, operator_rows, operator_metrics = [], [], [], []
    replay_max_seconds = {}
    for seed in (0, 1, 2):
        model, archive_path = verified_model(root, manifest, stats, "deepdb", seed, FEATURES, hashes)
        predictions = {key: predict(model, batch) for key, batch in batches.items()}
        _, saved = prediction_records(archive_path)
        ids, labels, expected = zip(*saved)
        if list(ids) != list(range(len(plans))):
            raise ValueError("Archived prediction order is inconsistent")
        np.testing.assert_allclose(labels, [p.plan_runtime / 1000 for p in plans], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(predictions["official"], expected, rtol=1e-5, atol=1e-6)
        replay_max_seconds[str(seed)] = float(np.max(np.abs(predictions["official"] - expected)))
        ineligible = sorted(set(range(len(plans))) - set(eligible))
        for key in ("official", "pg"):
            np.testing.assert_allclose(predictions[key][ineligible], predictions[key + "_local"][ineligible],
                                       rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(predictions["pg"][ineligible], predictions["pg_log_midpoint"][ineligible],
                                   rtol=1e-5, atol=1e-6)
        for i in eligible:
            row = mapping[i]
            record = {"seed": seed, "plan_index": i, "query_id": int(row["query_id"]),
                      "runtime_s": float(row["runtime_ms"]) / 1000,
                      "join_pg_rows": terminal_join(plans[i]).est_card,
                      "join_official_rows": terminal_join(plans[i]).dd_est_card,
                      "join_local_rows": float(row["local_deepdb_cardinality"])}
            record.update({key + "_s": float(predictions[key][i]) for key in terminal_conditions})
            rows.append(record)
        for condition in terminal_conditions:
            truth = np.array([plans[i].plan_runtime / 1000 for i in eligible])
            ratios = predictions[condition][eligible] / truth
            q = np.maximum(ratios, 1 / ratios)
            per_seed.append(dict(seed=seed, condition=condition, queries=len(q),
                                 median_q=float(np.median(q)), p95_q=float(np.percentile(q, 95)),
                                 max_q=float(np.max(q))))
        if opts.operator_cards:
            conditions = ("official", "pg", "local_operators", "log_midpoint")
            truth = np.array([p.plan_runtime / 1000 for p in plans])
            for i, observed in enumerate(truth):
                rec = dict(seed=seed, plan_index=i, query_id=int(mapping[i]["query_id"]), runtime_s=observed)
                rec.update({k + "_s": float(predictions[k][i]) for k in conditions})
                operator_rows.append(rec)
            for key in conditions:
                ratios = predictions[key] / truth
                errors = np.maximum(ratios, 1 / ratios)
                operator_metrics.append(dict(seed=seed, condition=key, queries=len(plans),
                                             median_q=float(np.median(errors)), p95_q=float(np.percentile(errors, 95)),
                                             max_q=float(np.max(errors))))
    opts.output.mkdir(exist_ok=True, parents=True)
    write_csv(opts.output / "bridge_runtime_predictions.csv", rows)
    write_csv(opts.output / "bridge_runtime_metrics.csv", per_seed)
    summary = dict(eligible_plan_indices=eligible, total_plans=len(plans),
                   mean_seed_median_q={key: statistics.mean(r["median_q"] for r in per_seed if r["condition"] == key)
                                       for key in terminal_conditions},
                   max_baseline_replay_absolute_seconds_by_seed=replay_max_seconds,
                   replay_rtol=1e-5, replay_atol_seconds=1e-6, input_sha256=hashes,
                   runtime=dict(torch=str(torch.__version__), dgl=dgl.__version__, numpy=np.__version__,
                                device="cpu", torch_threads=torch.get_num_threads()))
    (opts.output / "bridge_runtime_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary["mean_seed_median_q"])
    if opts.operator_cards:
        write_csv(opts.output / "operator_runtime_predictions.csv", operator_rows)
        write_csv(opts.output / "operator_runtime_metrics.csv", operator_metrics)
        operator_summary = dict(total_nodes=operator_count, queries=len(plans), seeds=3,
                                mean_seed_median_q={key: statistics.mean(
                                    r["median_q"] for r in operator_metrics if r["condition"] == key)
                                    for key in conditions},
                                operator_card_sha256=digest(opts.operator_cards),
                                input_sha256=hashes,
                                max_baseline_replay_absolute_seconds_by_seed=replay_max_seconds)
        (opts.output / "operator_runtime_summary.json").write_text(
            json.dumps(operator_summary, indent=2) + "\n", encoding="utf-8")
        print(operator_summary["mean_seed_median_q"])


if __name__ == "__main__":
    main()
