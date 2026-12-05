# From join size to query runtime

DSC5003 Track 2 replication of DeepDB and Zero-Shot Cost Models, with a frozen-model experiment on IMDb JOB-light. DeepDB predicts the row counts consumed by a query plan. ZeroShot uses plan features, including those counts, to predict execution time in seconds.


## Results

The local 10M DeepDB configuration achieved a median cardinality Q-error of **1.345** on 70 queries, close to **1.34** in the paper. Its maximum was **256.65**, versus **39.63** reported by the authors. A separate, replayable 1M relationship ensemble supplies the row estimates in the runtime experiment. [SQL-level counts](results/joblight_cardinalities.csv) · [Largest errors and SQL](results/joblight_cardinality_tail.csv)

The published executions yielded 50 usable plans. For each, we annotated every physical operator, ran three frozen IMDb-held-out ZeroShot checkpoints on CPU, and changed only the cardinality inputs. The course extension uses the geometric mean of the PostgreSQL and local DeepDB row estimates at each node and recomputes the child-cardinality features. The fusion weight is fixed at one half. Unsupported operators have a documented fallback. [541 operator records](results/operator_cards.csv) · [Node provenance](results/operator_card_audit.json)

| Inputs to the same three GNNs | Mean seed median Q | Mean seed P95 Q |
|---|---:|---:|
| PostgreSQL estimates | 1.226 | 2.115 |
| Local DeepDB with planner fallback | 1.265 | 2.081 |
| Fixed geometric mean | 1.222 | 2.010 |
| Authors’ offline augmentation | 1.217 | 2.624 |

The blend improves geometric-mean Q across seeds for 29 of 50 queries versus PG. The P95 difference corresponds to about 5% lower prediction error on these archived executions. This comparison holds physical plans fixed. The authors’ offline reference can consult observed rows when falling back to PostgreSQL. [Predictions in seconds](results/operator_runtime_predictions.csv) · [Results by seed](results/operator_runtime_metrics.csv)

On **fresh plans from the local PostgreSQL 11.5 IMDb instance**, all 70 queries received predictions. Thirty finished within the 12-second statement limit and 40 timed out. For the 30 measured queries, replacing only the final join estimate with local DeepDB improved median runtime Q from **2.438 to 1.759** and P95 from **7.375 to 5.189**. The fixed midpoint gave **2.375 / 5.961**. These are conditional results on completed statements. Eight of the 30 have no usable plan in the archived 50. [All timing dispositions](results/local_pg_observations.csv) · [Local terminal-join scores](results/local_terminal_metrics.csv)

## Verify from a fresh clone

From the repository root, run the following with Python 3.10+. The first command independently recomputes the paper comparison tables from the included numbers. The second rebuilds the model comparison tables from saved predictions. The third measures how the P95 result changes when each group of queries joining the same tables is left out. The last command runs the regression tests.

```powershell
python -B scripts/verify_tables.py
python -B scripts/paired_runtime.py
python -B scripts/workload_sensitivity.py
python -B -m unittest discover -s tests -v
```

Q is the maximum of observed/predicted and predicted/observed. Results use linear-interpolated P95 within a seed. The unit for pairing is the SQL, and repeated seeds share an execution label. In the separate model-mode comparison, seeds 0 and 1 have verified PG, DeepDB and exact-card models. All three DeepDB-card checkpoints are complete for the fixed-weight experiments. [Paired mode comparison](results/runtime_paired.csv) · [21-query terminal intervention](results/bridge_runtime_metrics.csv)

## Reproduce inference from the retained models

Use three sibling directories named `5003final`, `Deep DB` and `ZeroShot`, or supply the explicit paths supported by each script. The two implementation repositories below contain the paper algorithms, tests, environment instructions and data preparation code. Independent inference requires their official workload inputs and verified local training artifacts. The public tables can be rescored without those artifacts. A plain source checkout does not include the checkpoints.

| Component | Pinned source and preparation |
|---|---|
| DeepDB | [Reproduction at 8429655](https://github.com/VictoriaSU551/DSC5003-DeepDB/tree/8429655837c5e17638fa4f4c31bca7f501617f11). Use its Python 3.8 environment, JOB-light source SQL, verified 1M relationship ensemble, PostgreSQL estimates and 10M proxy result CSV. |
| ZeroShot | [Reproduction at 2c7c930](https://github.com/VictoriaSU551/ZeroShot/tree/2c7c930d428f661d3342d341f769be06ee4184f1). Use the official IMDb raw and parsed/augmented workload files, formal manifest, feature statistics, verified job directories and their label normalizers. Frozen inference used Python 3.11, PyTorch 2.4.1 and DGL 1.1.2 on CPU. |

Windows PowerShell commands from this repository root, with the original environments and retained artifacts available:

```powershell
$zs = '../ZeroShot/.venv-gpu/Scripts/python.exe'
$dd = '../Deep DB/.venv/Scripts/python.exe'
& $zs -B prepare_joblight.py
& $zs -B scripts/paired_runtime.py --zero ../ZeroShot
$env:PYTHONHASHSEED = '1'
& $dd -B scripts/build_operator_cards.py
& $zs -B run_bridge_inference.py --operator-cards results/operator_cards.csv
python -B scripts/verify_tables.py
```

`prepare_joblight.py` verifies SQL identities and replays the original parser. Thirteen raw entries have no analyzed plan and seven contain a zero-row operator. Only 21 of the 50 archive plans expose the final serial join directly under the count aggregate. The broader operator experiment covers all 50 with explicit handling of parallel and unsupported nodes. For the report figure, run `python scripts/plot_cardinality.py cardinality.png` with Matplotlib installed.

## Run the independent local timing experiment

This optional Windows benchmark uses the six-table `deepdb_job` database and the existing PG 11.5 cluster prepared by the DeepDB reproduction. It starts an offline cluster on loopback, checks the database identity, collects one timing attempt per SQL in seeded random order, and stops the instance it started. Use a new raw-output directory for each run. Inference reads estimate-only plans and checks the SQL identities before scoring completed observations.

```powershell
$raw = 'private/run-01'
$out = 'private/scored-01'
& $dd -B scripts/collect_local_pg.py --raw-output $raw --timeout-ms 12000
& $zs -B scripts/prepare_local_pg.py --raw $raw --output "$out/local_pg_observations.csv"
& $zs -B run_local_runtime.py --plans "$raw/local_pg_estimated_plans.json" --mapping "$raw/local_plan_index.csv" --timings "$out/local_pg_observations.csv" --terminal-cards results/joblight_cardinalities.csv --output $out
```

The terminal intervention replaces the final logical join's estimate immediately below COUNT(*) and updates the parent input. All 70 target-machine plans passed the structural gate. [Query dispositions](results/local_pg_observations.csv) · [Terminal intervention by seed](results/local_terminal_metrics.csv)

## Sources and attribution

- Benjamin Hilprecht, Andreas Schmidt, Moritz Kulessa, Alejandro Molina, Kristian Kersting and Carsten Binnig. *DeepDB: Learn from Data, not from Queries!* PVLDB 13(7), 992–1005, 2020. [Paper](https://doi.org/10.14778/3384345.3384349) · [Author code](https://github.com/DataManagementLab/deepdb-public)
- Benjamin Hilprecht and Carsten Binnig. *Zero-Shot Cost Models for Out-of-the-box Learned Cost Prediction.* PVLDB 15(11), 2361–2374, 2022. [Paper](https://doi.org/10.14778/3551793.3551799) · [Author code](https://github.com/DataManagementLab/zero-shot-cost-estimation) · [Released workloads](https://osf.io/ga2xj/)

Upstream notices for benchmark SQL and referenced code are in [notices](notices/). Data, trained weights and recorded queries retain their original provenance.
