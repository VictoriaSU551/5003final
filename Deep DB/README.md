# DeepDB on IMDb JOB-light

This component evaluates how well DeepDB estimates the number of rows produced by a join. The benchmark contains 70 SQL statements. Each statement returns a single count. The target is the number of matching rows entering the final `COUNT(*)` aggregate.

## Check the published results

Open PowerShell in this directory, `Deep DB`. The following check uses the Python standard library and works offline with Python 3.10 or later.

```powershell
python -B output/results/guoao_experiments/verify_results.py --repo-root .
```

The verifier matches each SQL statement and its SHA-256 digest to the benchmark, checks all 70 exact counts, and recomputes the metrics from 980 predictions. A successful run prints `"status": "PASS"` and `"official_benchmark_checked": true`. The saved predictions cover 13 DeepDB runs and a PostgreSQL 16.15 baseline on the same 70 statements.

| File or folder | Contents |
| --- | --- |
| [Benchmark SQL and counts](code/benchmarks/job-light/sql/) | The 70 JOB-light statements and reference answers, plus separate scaling and synthetic workloads. The synthetic set contains 5,000 queries and their reference counts. |
| [Experiment tables](output/results/guoao_experiments/) | `settings.json`, `predictions.csv`, `metrics.csv` and `truth_audit.csv` for the 14 settings. |
| [Timing records](output/results/guoao_experiments/query_timings_20261027/) | Original and executed SQL, successful elapsed times and 76 attempts. The files come from [the team's timing supplement](https://github.com/VictoriaSU551/DSC5003-DeepDB/pull/4). |
| [Paper comparison](output/results/fullpaper_cardinality_table1.csv) | Original Table 1 values and separate local results, including the 10M approximation of the paper's configuration. |
| [Core implementation](code/) | Data preparation, relational sum-product networks (RSPNs), ensemble construction, inference, evaluation and [regression tests](code/tests/). |

For positive counts, Q-error is the larger of estimate / actual and actual / estimate. A value of 1 is exact. The relationship ensemble with one million requested rows per RSPN and seed 1 achieved median Q-error 1.500 and P95 6.901. Its error was lower than PostgreSQL's on 66 of 70 queries. Runtime measurements form a separate audit. Query 59 returned the correct count through an equivalent grouped query in 9.074618 seconds. The original SQL has no completed runtime.

## Rebuild the relationship baseline

Use 64-bit Windows, PowerShell, [uv](https://docs.astral.sh/uv/), curl and internet access. The setup script installs Python 3.8.20 in the project, creates a virtual environment and installs the packages specified in [requirements.txt](requirements.txt) and [requirements-lock.txt](requirements-lock.txt). It installs SPFlow 0.0.40 separately. The default relationship baseline operates on CSV and HDF files and requires no running PostgreSQL service.

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
.venv/Scripts/python.exe -B -m pytest -q code/tests
.venv/Scripts/python.exe -B code/download_data.py
.venv/Scripts/python.exe -B code/reproduce.py all
```

The downloader checks the [CWI IMDb snapshot](https://event.cwi.nl/da/job/imdb.tgz) against the archive digest and extracts the six tables listed in [data/manifest.json](data/manifest.json). They contain 62,121,470 rows and occupy about 2.81 GB as CSVs. Allow additional disk space for the download, HDF files and trained models. The downloader reuses verified tables.

The baseline prepares the data, trains five RSPNs with a requested budget of one million rows each and evaluates all 70 queries. It reuses an existing model for the selected budget. The final step reloads the model, checks its structure and independently replays the predictions. Results go to `output/results/job_light_1000000.csv` and `output/results/verification_1000000.json`. Use a separate working copy to preserve the supplied baseline files. To repeat the model check after training, run `.venv/Scripts/python.exe -B code/verify_results.py`.

The 13-run comparison used three relationship budgets (10K, 100K and 1M) and three global seeds each. The RDC ensemble used seven RSPNs, with one 100K run and three 1M runs. Both methods used a learning threshold of 0.3 for the randomized dependence coefficient (RDC). RDC-based selection also used a threshold of 0.15, a budget factor of 5 and at most three joins per model. Recreating the complete comparison requires the recorded sampling, seed and PostgreSQL settings. The `all` command runs the single relationship baseline.

## Provenance and licensing

This selection uses the [team's published code and results at 24bd5a0](https://github.com/VictoriaSU551/DSC5003-DeepDB/tree/24bd5a0f3fa8cc6cbdeddd1276b828bd7b71f5ba) and [two timing CSVs at a3e3a66](https://github.com/VictoriaSU551/DSC5003-DeepDB/tree/a3e3a66d868cd427f1d0fe48ceed5516805222c6/output/results/guoao_experiments/query_timings_20261027). The [complete evidence directory](https://github.com/VictoriaSU551/DSC5003-DeepDB/tree/24bd5a0f3fa8cc6cbdeddd1276b828bd7b71f5ba/output/results/guoao_experiments/evidence) includes archived logs, model fingerprints and source snapshots. From the root of that full repository at the linked revision, run `python -B output/results/guoao_experiments/verify_evidence.py` to verify the archive.

The implementation builds on Hilprecht et al., [*DeepDB: Learn from Data, not from Queries!*](https://doi.org/10.14778/3384345.3384349), PVLDB 13(7), 2020, pp. 992–1005, and the [authors' implementation at 655ada13](https://github.com/DataManagementLab/deepdb-public/tree/655ada13a043a4226a239b0c0a65bcdefef87a02). The [MIT license](LICENSE) and [upstream license](code/LICENSE) retain the Data Management Lab copyright notice. The IMDb data and external software retain their respective terms.
