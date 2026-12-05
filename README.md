# Estimating join sizes and query runtimes with DeepDB and ZeroShot

**DSC5003 Storing and Retrieving Data · Track 2**

[Public submission](https://github.com/VictoriaSU551/5003final/tree/track2-submission) · [Download the source ZIP](https://github.com/VictoriaSU551/5003final/archive/refs/heads/track2-submission.zip)

DeepDB estimates how many rows a join will produce. ZeroShot predicts runtime from the physical plan and its row estimates. We tested whether combining two estimates improves runtime predictions when the query, plan, trained model and measured time stay fixed.

## Run the evaluation

Use Python 3.10 or later with its standard SQLite module. From the directory containing this README, run the following command. The offline evaluation uses the included data and the Python standard library. It requires no installation, database server or GPU.

```sh
python -B verify.py
```

A successful run ends with `All offline checks passed.` The command executes two SQL examples in memory, checks the DeepDB workload and counts, recomputes the ZeroShot summaries from per-seed scores, scores paired predictions, repeats the table-group analysis and runs the joint regression tests.

To clone this exact submission branch, run the following commands.

```sh
git clone --branch track2-submission --single-branch https://github.com/VictoriaSU551/5003final.git DSC5003-Track2
cd DSC5003-Track2
python -B verify.py
```

## Implementation and data

| Component | Source code | Data and tests |
| --- | --- | --- |
| [DeepDB](Deep%20DB/README.md) | Relational sum-product networks, ensemble selection, sampling and cardinality inference in [code](Deep%20DB/code/) | [70 JOB-light queries and 5,000 synthetic queries with reference counts](Deep%20DB/code/benchmarks/job-light/sql/), [predictions and timing records](Deep%20DB/output/results/guoao_experiments/), [tests](Deep%20DB/code/tests/) |
| [ZeroShot](ZeroShot/README.md) | [Graph neural networks](ZeroShot/models/), feature encoding, training and cross-database evaluation | [Per-seed scores and summaries](ZeroShot/results/) for 20 databases and four IMDb sizes, [tests](ZeroShot/tests/) |
| [Joint experiment](5003final/README.md) | [Operator row estimates](5003final/scripts/build_operator_cards.py), [frozen-model inference](5003final/run_bridge_inference.py) and [evaluation](5003final/scripts/verify_tables.py) | [Query-level predictions, plans mapped to queries, operator annotations and execution times](5003final/results/), [tests](5003final/tests/) |
| [SQL example](example/) | [Grouped count](example/grouped_count.sql) for JOB-light query 59, using zero-based query IDs | [Synthetic film data](example/films.sql) with duplicate matches, filtered rows and a missing join partner. The direct join and the rewrite both return 13, then 0 after removing all keywords. |

## Results reproduced from the included tables

| Experiment | Scope | Result |
| --- | --- | --- |
| DeepDB | 13 training runs and one PostgreSQL baseline, 70 statements each | The 1M relationship ensemble at seed 1 had lower cardinality Q-error than PostgreSQL on 66 of 70 statements. |
| ZeroShot | 20 held-out databases, two row-count inputs and three seeds | With DeepDB estimates, the median across database scores was 1.188, compared with 4.436 for calibrated PostgreSQL cost. |
| Fixed-plan comparison | 50 archived plans, 541 operators and three checkpoints | The geometric mean of PostgreSQL and local DeepDB estimates reduced mean P95 runtime Q-error from 2.115 to 2.010. The change varied by seed. |

For positive values, Q-error is the larger of prediction divided by observation and its reciprocal. A value of 1 is exact. The fixed-plan experiment measures prediction accuracy. Measuring a speedup requires executing the plans selected with the alternative estimates. In the separate local timing experiment, 30 of 70 queries finished within the time limit. Only those 30 have measured runtimes for scoring.

## Rebuild the models

Use separate environments for [DeepDB on Python 3.8.20](Deep%20DB/README.md) and [ZeroShot on Python 3.11](ZeroShot/README.md). Each guide provides dependency versions, data retrieval commands, training examples and component tests. The full training inputs are available from the [CWI IMDb snapshot](https://event.cwi.nl/da/job/imdb.tgz) and the [ZeroShot workload release](https://osf.io/ga2xj/). The download scripts verify the source archives. Full inference requires the corresponding trained models, preprocessing statistics and execution plans. The ZIP contains the evaluation data and code. The multi-gigabyte source archives and model checkpoints are separate.

## Papers and code

- Hilprecht et al. [DeepDB: Learn from Data, not from Queries!](https://doi.org/10.14778/3384345.3384349) PVLDB 13(7), 2020. [Upstream implementation](https://github.com/DataManagementLab/deepdb-public) · [Team repository](https://github.com/VictoriaSU551/DSC5003-DeepDB)
- Hilprecht and Binnig. [Zero-Shot Cost Models for Out-of-the-box Learned Cost Prediction](https://doi.org/10.14778/3551793.3551799) PVLDB 15(11), 2022. [Upstream implementation](https://github.com/DataManagementLab/zero-shot-cost-estimation) · [Team repository](https://github.com/VictoriaSU551/ZeroShot)
- [Team experiment](https://github.com/VictoriaSU551/5003final/tree/c1ea552fc27a67d926aac16cdeb27270a25f7085) · [Query timing records](https://github.com/VictoriaSU551/DSC5003-DeepDB/pull/4)

The component directories retain the original licenses and attribution notices. The additional SQL example and [workload sensitivity analysis](5003final/scripts/workload_sensitivity.py) are included in this submission branch.
