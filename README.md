# Time-Aware Synthetic AML Prediction

An academic project that measures how transaction-time variation affects money-laundering classification on the user-supplied **IBM AML-Data Public Dataset A**. This is a synthetic AML dataset, not the IEEE-CIS credit-card fraud dataset. The target is `IsLaundering`; no fraud labels or IEEE-CIS field assumptions are used.

## Dataset provenance and observed contents

The supplied directory contains `Dataset_A-45M_Transactions (Feb 2021)/trans_3000p2_list.txt.bz2`, a bzip2 CSV with timestamp, originating/destination bank and account identifiers, received/paid amounts and currencies, payment format, and `Is Laundering`. Its timestamps cover January 2019 and the source file is not ordered chronologically. The accompanying IBM PDF describes synthetic agent-generated financial activity and laundering labels.

A full streaming scan of the supplied file measured **45,406,931 rows**: **55,423** positive laundering labels and **45,351,508** non-laundering labels. The PDF lists 45,351,509 non-laundering rows, one more than the actual file scan. The scan value is used in reports. A note in the supplied folder describes a newer six-dataset release, but those files are not present; this project follows your instruction to use the file actually supplied.

The source data are synthetic and cover one simulated month. Results can describe this dataset only; they do not establish real-world AML effectiveness or temporal behavior across real institutions.

## Structure

```text
app/                  Streamlit overview plus analysis and prediction pages
src/                  Chunked ingestion, features, training, drift, inference, explanation
data/processed/        Generated Parquet, external-sort output (git-ignored)
models/                Local model/schema artifacts (git-ignored)
outputs/metrics/       Generated real-data metrics (git-ignored)
outputs/figures/       Generated EDA/SHAP charts (git-ignored)
outputs/reports/       Generated research summary (git-ignored)
notebooks/             Reproducible workflow notebooks
tests/                 Unit and inference contract tests
```

## Installation

Python 3.11+ is supported; this project was exercised with Python 3.14.3.

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

DuckDB is used for an external-memory timestamp sort and ordered history windows; PyArrow writes chunked Parquet. The source archive is read from its supplied location and is never copied into the repository.

On macOS, the XGBoost wheel also requires the OpenMP runtime. If import reports that `libomp.dylib` is missing, install it with Homebrew (`brew install libomp`) before training or launching the model-backed app.

## Prepare and train

```bash
python -m src.train --source "/Users/ashu/Downloads/AML-Data-Public/Dataset_A-45M_Transactions (Feb 2021)/trans_3000p2_list.txt.bz2"
```

The command converts the compressed CSV to typed Parquet in 500,000-row chunks, externally sorts all rows by source `Timestamp` and original row order for ties, and computes strictly prior source/destination account activity. It then trains Logistic Regression, Random Forest, and XGBoost, performs chronological and random-split comparisons, selects a model using validation PR-AUC, chooses its operating threshold on the validation sample, evaluates an untouched later time sample in sequential windows, compares baseline with prior-account features, measures feature/label drift separately from performance, simulates retraining, and saves artifacts/reports.

Resource-bounded study settings are explicit in `outputs/metrics/evaluation.json`:

- Chronological split boundaries are selected over the complete timestamp-sorted file while keeping equal minute-resolution timestamps in the same period.
- Up to 1,000,000 real rows are deterministically sampled from the earlier training interval; up to 500,000 rows are sampled from each validation and test interval.
- The random baseline uses a deterministic hash sample of up to 500,000 rows, followed by a reproducible stratified split.
- Hyperparameter selection uses chronological `TimeSeriesSplit` on up to the earliest 80,000 sampled training rows; the chosen parameters are refit on the full training sample.
- The evaluation reports sample sizes and boundaries. It does not claim that each fitted model used all 45 million rows.

The enhanced features are SQL windows with a frame ending at the immediately preceding event. They use prior source-account transaction count, prior mean amount paid within payment currency, and prior destination-account count; they do not use the target. Original source row number is used only to order same-minute records and is excluded from the model schema.

Use `--train-rows`, `--validation-rows`, and `--test-rows` to set sample caps. `--no-tune` skips the compact search. After a successful preparation, `--skip-prepare` reuses the Parquet parts and sorted Parquet file. Do not report a capped run as training on the entire dataset.

## Dashboard

```bash
streamlit run app/app.py
```

The pages show actual generated data and results only. Dataset preview reads a bounded chronological segment from local Parquet. The deploy bundle includes a 50,000-row real chronological preview, model, SHAP explainer, generated metrics, figures, and report; it excludes the original 810 MB compressed source and the full prepared Parquet data. The preview lets hosted analysis pages render without copying the full dataset to the app host. The prediction form and batch CSV use the exact saved transaction schema; categorical choices come from the historical training sample. Unknown or extra columns are rejected instead of silently remapped. CSV uploads are limited to 10 MB.

The prediction page displays laundering probability and class, an academic-use disclaimer, and local SHAP contributions if the installed explainer artifact supports them. Attribution describes model output, not causation.

## Tests

```bash
pytest -q
```

Tests use small in-memory or temporary compressed fixtures only for software-contract checks. Those fixtures are not used to produce the project's research metrics.

## License and data handling

The code in this repository is MIT-licensed. The supplied dataset directory states that the data are released under **CDLA-Sharing-1.0**; retain the dataset's own license and attribution requirements when using or redistributing it. The raw archive, prepared Parquet, models, metrics, and charts are git-ignored. Never add the original data or credentials to a public repository.

## Deployment

After training, `python -m src.package_artifacts --output /path/to/aml_deployment_bundle.zip` packages the reduced prediction model/schema, SHAP explainer, bounded 50,000-row preview, and generated metrics/figures/reports, not the raw archive or full prepared Parquet. The preview is derived from the supplied synthetic dataset; retain its CDLA-Sharing-1.0 terms and attribution. Store the bundle in access-controlled HTTPS object storage and configure `AML_ARTIFACT_URL` and optional `AML_ARTIFACT_SHA256` in Streamlit secrets. Publish the code repository and deploy only after approval. A deployment is not considered complete until its public URL, pages, and inference flow have been verified.

## Demonstration

1. Review measured full-file label counts and chronological holdout metrics on Overview.
2. Explore the bounded chronological preview and transaction distributions.
3. Compare model and split metrics, confusion matrices, and feature sets.
4. Inspect ordered test windows, historical-versus-retrained results, and distribution drift separately.
5. Use the downloaded schema template for manual or batch AML risk estimates and inspect SHAP contributions when available.

## Research limitations

The source is synthetic and spans one month. Source labels are generated by the simulation, including transitive laundering labels. The exact timestamp resolution is one minute, so source row order is only used to consistently order tied timestamps. Sampled evaluation has uncertainty, especially for rare positive labels; report sample counts alongside scores. The retraining experiment assumes validation labels are available by the simulated refresh point. PSI/KS/chi-square results do not by themselves prove concept drift, and statistical tests are not multiplicity-adjusted.
