# ZeroShot runtime prediction

This component reproduces the standard-workload comparison in Figure 4 and the IMDb data-size experiment in Figure 7 of Hilprecht and Binnig, [Zero-Shot Cost Models for Out-of-the-box Learned Cost Prediction](https://doi.org/10.14778/3551793.3551799), PVLDB 15(11), 2361–2374 (2022).

Run the commands below from the `ZeroShot` directory. Use a separate Python 3.11 environment for this component.

## Check the submitted results on a CPU

The following 30 fixture tests need only Python and pytest. They check source and test separation, coverage, Q-error calculations, grouping by seed, and rejection of inconsistent records. They run offline after installation.

```sh
python -m pip install pytest==8.2.2
python -B -m pytest -p no:cacheprovider -q tests/test_figure4_results.py tests/test_figure7_results.py
```

The reported values are in [Figure 4 results](results/figure4/aggregate_metrics.csv) and [Figure 7 results](results/figure7/summary.csv). The [manifest](results/manifest.json) records SHA-256 checksums for six published files. The following standard-library command checks their contents.

```sh
python -c "import hashlib,json,pathlib; p=pathlib.Path('results'); s=json.loads((p/'manifest.json').read_text())['sources']; assert all(hashlib.sha256((p/g/f).read_bytes()).hexdigest()==h for g,v in s.items() for f,h in v['published_file_sha256'].items()); print('All six result files verified')"
```

## Recreate training with the authors’ data

Install the CPU dependencies and make sure `curl` is on the system path. The downloader fetches the two preprocessed archives from the [authors’ OSF project](https://osf.io/ga2xj/), checks SHA-256 and ZIP integrity, and creates `data/manifest.json` and `data/runs/`. Allow several GB of storage. The supplied model inputs already contain PostgreSQL plans, runtime labels and cardinality annotations.

```sh
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-repro.txt
python -B download_data.py
python -B reproduce.py --mode deepdb --epochs 5
python -B verify_results.py
```

This short run holds out IMDb, samples source workloads, trains on CPU and checks checkpoint reloads. The other modes are `postgres` and `exact`. The direct dependencies are in `requirements-repro.txt`, with a CPU environment snapshot in `requirements-lock.txt`.

For a full-budget example, the following commands select the IMDb fold, DeepDB estimates and seed 0. The runner stores new checkpoints and metrics under `output/full_reproduction/`. Repeat the same run command to resume. Keep the Python environment, device, inputs and code fixed within a run directory.

```sh
python -B full_reproduction.py plan --job imdb_deepdb_s0 --device cpu
python -B full_reproduction.py run --job imdb_deepdb_s0 --device cpu
python -B full_reproduction.py verify --job imdb_deepdb_s0 --device cpu
```

## Implementation and scope

- `models/`, `train.py` and `setup/tuned_hyperparameters/` implement graph construction, feature encoding, message passing, training and model selection. Our version limits updates to nodes receiving messages and maps unseen categories to zero vectors.
- `cross_db_benchmark/` contains the plan parser. `query_identity_audit.py` checks SQL identity across data sizes. The upstream DBGen and cardinality source files are retained for parser provenance. The commands above start from preprocessed plans.
- `scaled_optimizer_baseline.py` calibrates root cost on the source databases. `figure4_results.py` and `figure7_results.py` aggregate full experiment outputs. `figure10_results.py` supplies shared audit functions. Rebuilding the original aggregates requires the matching run records and checkpoints, which are excluded from the submission. The public tables support direct inspection of the results.
- The standard test used 20 held-out databases, 5,000 test queries per database and three seeds for each of two GNN inputs. Across 120 verified models, the median of database-level mean seed medians was 1.188 with DeepDB estimates and 1.126 with observed rows. Calibrated cost scored 4.436. Observed rows are available after execution.
- The size experiment used 1×, 2×, 4× and 8× IMDb data. The summary distinguishes all valid records from 2,816 SQL statements shared by all sizes. These results cover GNN and linear baselines. The separate PostgreSQL-input ablation has two verified seeds out of three.

Source versions are the [authors’ implementation](https://github.com/DataManagementLab/zero-shot-cost-estimation/tree/9ceabbdd753b6ce0c21a23cd6e64214e60e1197c) and the [course reproduction](https://github.com/VictoriaSU551/ZeroShot/tree/2c7c930d428f661d3342d341f769be06ee4184f1). See [Apache License 2.0](LICENSE.md) and [NOTICE](NOTICE) for attribution.
