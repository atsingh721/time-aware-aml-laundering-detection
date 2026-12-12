"""Train time-aware AML classifiers on the supplied IBM synthetic transaction data."""
from __future__ import annotations

import argparse
import gc
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.drift import drift_report, label_rate_change
from src.eda import save_eda_figures
from src.evaluate import classification_metrics, sequential_windows
from src.features import TARGET, build_preprocessor, make_features
from src.preprocessing import prepare_aml_parquet, sort_aml_with_history

SEED = 2026
RAW_COLUMNS = ["Timestamp", "FromBank", "FromAccount", "ToBank", "ToAccount", "AmountReceived",
               "ReceivingCurrency", "AmountPaid", "PaymentCurrency", "PaymentFormat"]


def model_spaces(seed=SEED):
    return {
        "logistic_regression": (LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear", random_state=seed),
                                {"estimator__C": [.1, 1.0, 10.0]}),
        "random_forest": (RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample", min_samples_leaf=5,
                                                  max_depth=12, max_features="sqrt", n_jobs=1, random_state=seed),
                          {"estimator__max_depth": [8, 12], "estimator__min_samples_leaf": [3, 8]}),
        "xgboost": (XGBClassifier(n_estimators=300, max_depth=5, learning_rate=.05, subsample=.8, colsample_bytree=.8,
                                  reg_lambda=2, eval_metric="aucpr", tree_method="hist", n_jobs=1, random_state=seed, verbosity=0),
                    {"estimator__max_depth": [4, 6], "estimator__learning_rate": [.04, .08]}),
    }


def make_pipeline(X, estimator):
    return Pipeline([("preprocess", build_preprocessor(X)), ("estimator", estimator)])


def fit_search(name, estimator, params, X, y, *, tune=True):
    base = clone(estimator)
    if tune and len(X) >= 5000 and y.nunique() == 2:
        # CV uses only the earliest 80K training sample; selected params refit on
        # the complete training sample. TimeSeriesSplit never shuffles.
        n = min(len(X), 80_000)
        search_estimator = clone(base)
        if name == "xgboost":
            search_estimator.set_params(scale_pos_weight=1.0)
        search = RandomizedSearchCV(make_pipeline(X, search_estimator), params,
                                    n_iter=min(3, max(1, int(np.prod([len(v) for v in params.values()])))),
                                    scoring="average_precision", cv=TimeSeriesSplit(n_splits=3),
                                    random_state=SEED, n_jobs=1, refit=False, error_score="raise")
        search.fit(X.iloc[:n], y.iloc[:n])
        best_params = {k.removeprefix("estimator__"): v for k, v in search.best_params_.items()}
        base.set_params(**best_params)
    else:
        best_params = {}
    if name == "xgboost":
        base.set_params(scale_pos_weight=float((y == 0).sum() / max((y == 1).sum(), 1)))
    model = make_pipeline(X, base)
    model.fit(X, y)
    return model, {f"estimator__{k}": v for k, v in best_params.items()}


def _sample(con, parquet_path, where_sql, modulus, limit, params=()):
    query = f"SELECT * FROM read_parquet(?) WHERE ({where_sql}) AND (hash(_source_row) % {int(modulus)} = 0) ORDER BY Timestamp, _source_row LIMIT {int(limit)}"
    return con.execute(query, [str(parquet_path), *params]).df()


def _boundaries(con, parquet_path):
    return con.execute("""
      WITH timeline AS (SELECT Timestamp, count(*) AS n FROM read_parquet(?) GROUP BY Timestamp),
      cumulative AS (SELECT Timestamp, sum(n) OVER (ORDER BY Timestamp ROWS UNBOUNDED PRECEDING) AS seen,
                     sum(n) OVER () AS total FROM timeline)
      SELECT min(Timestamp) FILTER (WHERE seen >= total * 0.70),
             min(Timestamp) FILTER (WHERE seen >= total * 0.85),
             max(Timestamp), sum(total) / count(*)
      FROM cumulative
    """, [str(parquet_path)]).fetchone()


def _threshold_for_f1(y, prob):
    precision, recall, thresholds = precision_recall_curve(np.asarray(y), np.asarray(prob))
    if not len(thresholds):
        return .5, 0.0
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    index = int(np.nanargmax(f1))
    return float(thresholds[index]), float(f1[index])


def _save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=lambda v: v.item() if hasattr(v, "item") else str(v)))


def run(source, *, parquet_dir="data/processed/aml_parts", sorted_path="data/processed/aml_sorted.parquet",
        train_rows=1_000_000, validation_rows=500_000, test_rows=500_000,
        models_dir="models", outputs_dir="outputs", tune=True, prepare=True):
    if prepare:
        manifest = prepare_aml_parquet(source, parquet_dir)
        sort_aml_with_history(parquet_dir, sorted_path)
    else:
        manifest = json.loads((Path(parquet_dir) / "manifest.json").read_text())
    parquet_path = Path(sorted_path).resolve()
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Chronologically sorted parquet is missing: {parquet_path}")
    con = duckdb.connect()
    train_end, val_end, latest, _ = _boundaries(con, parquet_path)
    null_fields = RAW_COLUMNS + [TARGET]
    null_expr = ",".join(f"count(*) FILTER (WHERE {col} IS NULL)" for col in null_fields)
    full_stats = con.execute(f"""
      SELECT count(*), sum(IsLaundering), min(Timestamp), max(Timestamp), {null_expr}
      FROM read_parquet(?)
    """, [str(parquet_path)]).fetchone()
    total, positive, min_time, max_time = full_stats[:4]
    missing_counts = dict(zip(null_fields, map(int, full_stats[4:])))
    train = _sample(con, parquet_path, "Timestamp <= ?", 31, train_rows, [train_end])
    validation = _sample(con, parquet_path, "Timestamp > ? AND Timestamp <= ?", 14, validation_rows, [train_end, val_end])
    test = _sample(con, parquet_path, "Timestamp > ?", 14, test_rows, [val_end])
    # Reproducible 1% hash sample for a random-split baseline; test rows stay isolated.
    random_sample = con.execute("SELECT * FROM read_parquet(?) WHERE hash(_source_row) % 100 = 0 LIMIT 500000", [str(parquet_path)]).df()
    con.close()
    for name, frame in [("train", train), ("validation", validation), ("test", test), ("random baseline", random_sample)]:
        if len(frame) < 1000 or frame[TARGET].nunique() < 2:
            raise ValueError(f"The {name} sample has insufficient rows or does not contain both target classes; adjust sample sizes and inspect timestamp boundaries.")
    print(f"Loaded real AML samples: train={len(train):,}, validation={len(validation):,}, test={len(test):,}, random={len(random_sample):,}", flush=True)

    root_out, root_models = Path(outputs_dir), Path(models_dir)
    for sub in ["metrics", "figures", "reports"]:
        (root_out / sub).mkdir(parents=True, exist_ok=True)
    root_models.mkdir(parents=True, exist_ok=True)
    print("Generating descriptive figures from the random baseline sample…", flush=True)
    save_eda_figures(random_sample[RAW_COLUMNS + [TARGET]], root_out / "figures")

    y_random = random_sample[TARGET].astype(int)
    random_sample_size = len(random_sample)
    rand_tr, rand_te = train_test_split(np.arange(len(random_sample)), test_size=.2,
                                        random_state=SEED, stratify=y_random)
    random_results, spaces = {}, model_spaces()
    for name, (estimator, params) in spaces.items():
        print(f"Fitting random-split baseline: {name}", flush=True)
        Xr = make_features(random_sample[RAW_COLUMNS], enhanced=False)
        model, _ = fit_search(name, estimator, params, Xr.iloc[rand_tr], y_random.iloc[rand_tr], tune=False)
        random_results[name] = classification_metrics(y_random.iloc[rand_te], model.predict_proba(Xr.iloc[rand_te])[:, 1])
        del model, Xr
        gc.collect()
    del random_sample, y_random
    gc.collect()

    Xtr = make_features(train[RAW_COLUMNS], enhanced=False)
    Xv = make_features(validation[RAW_COLUMNS], enhanced=False)
    ytr, yv, yte = train[TARGET].astype(int), validation[TARGET].astype(int), test[TARGET].astype(int)
    tuning, validation_results, selected_model, historical = {}, {}, None, None
    best_pr = -1.0
    for name, (estimator, params) in spaces.items():
        print(f"Time-series tuning and fitting: {name}", flush=True)
        model, best_params = fit_search(name, estimator, params, Xtr, ytr, tune=tune)
        prob = model.predict_proba(Xv)[:, 1]
        scores = classification_metrics(yv, prob)
        tuning[name] = best_params; validation_results[name] = scores
        score = scores["pr_auc"] if scores["pr_auc"] is not None else -1
        if score > best_pr:
            historical, selected_model, best_pr = model, name, score
        else:
            del model
        gc.collect()
    validation_probability = historical.predict_proba(Xv)[:, 1]
    threshold, validation_best_f1 = _threshold_for_f1(yv, validation_probability)
    selected_validation = classification_metrics(yv, validation_probability, threshold)

    Xte = make_features(test[RAW_COLUMNS], enhanced=False)
    historical_test_prob = historical.predict_proba(Xte)[:, 1]
    historical_test = classification_metrics(yte, historical_test_prob, threshold)
    temporal_rows, drift_rows = [], []
    window_indices = sequential_windows(np.arange(len(test)), 5)
    for i, indexes in enumerate(window_indices, 1):
        window = test.iloc[indexes]
        wX = make_features(window[RAW_COLUMNS], enhanced=False)
        wp = historical.predict_proba(wX)[:, 1]
        temporal_rows.append({"window": i, "start_timestamp": str(window.Timestamp.min()),
                              "end_timestamp": str(window.Timestamp.max()),
                              **classification_metrics(window[TARGET], wp, threshold)})
        dr = drift_report(train[RAW_COLUMNS], window[RAW_COLUMNS], RAW_COLUMNS)
        dr.insert(0, "window", i); drift_rows.append(dr)
        del wX, wp, dr
    temporal = pd.DataFrame(temporal_rows)
    drift = pd.concat(drift_rows, ignore_index=True)

    # Enhanced ablation: strictly prior account activity from external-memory SQL windows.
    Xen_train = make_features(train.drop(columns=["_source_row"]), enhanced=True)
    Xen_test = make_features(test.drop(columns=["_source_row"]), enhanced=True)
    enhanced_estimator = clone(spaces[selected_model][0])
    if tuning[selected_model]:
        enhanced_estimator.set_params(**{k.removeprefix("estimator__"): v for k, v in tuning[selected_model].items()})
    if selected_model == "xgboost":
        enhanced_estimator.set_params(scale_pos_weight=float((ytr == 0).sum() / max((ytr == 1).sum(), 1)))
    enhanced_model = make_pipeline(Xen_train, enhanced_estimator).fit(Xen_train, ytr)
    print(f"Evaluating enhanced prior-account features with {selected_model}", flush=True)
    enhanced_scores = classification_metrics(yte, enhanced_model.predict_proba(Xen_test)[:, 1], threshold)

    # Validation permutation importance is limited to 10K real validation observations.
    perm_idx = np.random.default_rng(SEED).choice(len(Xv), min(10_000, len(Xv)), replace=False)
    imp_result = permutation_importance(historical, Xv.iloc[perm_idx], yv.iloc[perm_idx], n_repeats=3,
                                        random_state=SEED, scoring="average_precision", n_jobs=1)
    importance = pd.DataFrame({"feature": Xv.columns, "importance_mean": imp_result.importances_mean,
                               "importance_std": imp_result.importances_std}).sort_values("importance_mean", ascending=False)
    importance.to_csv(root_out / "metrics" / "feature_importance.csv", index=False)
    feature_explain_sample = Xv.sample(min(250, len(Xv)), random_state=SEED)
    categories = {c: train[c].dropna().astype(str).value_counts().head(40).index.tolist()
                  for c in RAW_COLUMNS if c != "Timestamp" and not pd.api.types.is_numeric_dtype(train[c])}
    example_timestamp = train["Timestamp"].min().strftime("%Y/%m/%d %H:%M")
    train_sample_size, validation_sample_size, test_sample_size = len(train), len(validation), len(test)
    label_change = label_rate_change(ytr, yte)
    Xcombined = pd.concat([Xtr, Xv], ignore_index=True)
    ycombined = pd.concat([ytr, yv], ignore_index=True)
    feature_columns = list(Xcombined.columns)
    # Retraining simulation assumes all labels through the validation period are known.
    refreshed_estimator = clone(spaces[selected_model][0])
    if tuning[selected_model]:
        refreshed_estimator.set_params(**{k.removeprefix("estimator__"): v for k, v in tuning[selected_model].items()})
    if selected_model == "xgboost":
        refreshed_estimator.set_params(scale_pos_weight=float((ycombined == 0).sum() / max((ycombined == 1).sum(), 1)))
    refreshed = make_pipeline(Xcombined, refreshed_estimator).fit(Xcombined, ycombined)
    print(f"Evaluating later-label retraining with {selected_model}", flush=True)
    retrained_test = classification_metrics(yte, refreshed.predict_proba(Xte)[:, 1], threshold)
    del Xtr, Xv, ytr, yv, train, validation, test, Xen_train, Xen_test
    gc.collect()

    report = {
        "dataset": manifest["dataset"], "data_type": "synthetic AML money-laundering transactions",
        "target_column": TARGET, "positive_label": "Laundering", "negative_label": "Not laundering",
        "rows": int(total), "positive_count": int(positive), "positive_rate": float(positive / total),
        "missing_counts": missing_counts,
        "missing_percentages": {k: float(v / total * 100) for k, v in missing_counts.items()},
        "timestamp_start": str(min_time), "timestamp_end": str(max_time),
        "time_boundaries": {"train_end": str(train_end), "validation_end": str(val_end), "test_start": str(val_end), "test_end": str(max_time)},
        "sample_sizes": {"random_baseline_total": random_sample_size, "chronological_train": train_sample_size,
                         "chronological_validation": validation_sample_size, "chronological_test": test_sample_size,
                         "train_sampling": "deterministic hash(_source_row) modulo 31 within train time interval",
                         "validation_test_sampling": "deterministic hash(_source_row) modulo 14 within each time interval"},
        "selected_model": selected_model, "threshold": threshold,
        "threshold_selection": "max F1 on chronological validation sample; never selected on final test",
        "validation_best_f1": validation_best_f1, "tuning": tuning,
        "models": {name: {"random_test": random_results[name], "chronological_validation": validation_results[name],
                          "selected_by_validation_pr_auc": name == selected_model} for name in spaces},
        "selected_chronological_validation": selected_validation,
        "historical_test": historical_test, "retrained_test": retrained_test,
        "label_rate_test_vs_train": label_change,
        "experiment_config": {"seed": SEED, "target": "IsLaundering", "enhanced": False,
                              "python": platform.python_version(), "trained_at_utc": datetime.now(timezone.utc).isoformat(),
                              "train_rows": train_sample_size, "validation_rows": validation_sample_size, "test_rows": test_sample_size},
        "assumptions": ["Source labels and transactions are synthetic, generated by IBM's multi-agent financial world simulation.",
                        "Source timestamps are provided at minute resolution for January 2019; equal timestamps stay in one split.",
                        "The original compressed file is not in chronological order; sorting uses Timestamp then source row for ties.",
                        "Training/evaluation use the real source rows but deterministic capped samples for resource-bounded ML.",
                        "Retraining assumes validation labels are available by the simulated refresh point.",
                        "Feature drift, label-rate change, and predictive performance change are distinct measurements."],
    }
    model_comparison = report["models"]
    _save_json(root_out / "metrics" / "evaluation.json", report)
    _save_json(root_out / "metrics" / "feature_ablation.json", {
        "baseline": historical_test, "enhanced_prior_account_history": enhanced_scores,
        "selected_estimator": selected_model, "same_chronological_periods": True,
        "note": "Enhanced fields are strictly prior-only source/destination account counts and prior sender mean paid amount, computed by timestamp-ordered SQL windows."})
    temporal.to_csv(root_out / "metrics" / "temporal_windows.csv", index=False)
    drift.to_csv(root_out / "metrics" / "drift.csv", index=False)
    metadata = {"selected_model": selected_model, "raw_columns": RAW_COLUMNS, "feature_columns": feature_columns,
                "enhanced": False, "threshold": threshold, "dataset": manifest["dataset"],
                "target_column": TARGET, "positive_label": "Laundering", "category_options": categories,
                "example_timestamp": example_timestamp,
                "trained_at_utc": report["experiment_config"]["trained_at_utc"],
                "schema_note": "Reduced online AML transaction schema. Categorical dropdown options are observed in the historical training sample."}
    joblib.dump(refreshed, root_models / "dashboard_model.joblib", compress=3)
    _save_json(root_models / "dashboard_metadata.json", metadata)
    _save_json(root_out / "metrics" / "dashboard_model.json", retrained_test)
    try:
        print("Computing SHAP explanations…", flush=True)
        import shap
        import matplotlib.pyplot as plt
        prep = refreshed.named_steps["preprocess"]
        estimator = refreshed.named_steps["estimator"]
        bg = prep.transform(Xcombined.sample(min(100, len(Xcombined)), random_state=SEED))
        expl_sample = prep.transform(feature_explain_sample)
        # SHAP's sklearn tree adapter expects dense matrices. These samples are
        # deliberately capped, so densification stays bounded (100 + 250 rows).
        if hasattr(bg, "toarray"):
            bg = bg.toarray()
        if hasattr(expl_sample, "toarray"):
            expl_sample = expl_sample.toarray()
        explainer = shap.TreeExplainer(estimator, data=bg, model_output="raw")
        shap_values = explainer(expl_sample, check_additivity=False)
        joblib.dump(explainer, root_models / "dashboard_shap_explainer.joblib", compress=3)
        values = np.asarray(shap_values.values)
        if values.ndim == 3: values = values[:, :, -1]
        shap_importance = pd.DataFrame({"feature": prep.get_feature_names_out(), "mean_abs_shap": np.abs(values).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
        shap_importance.to_csv(root_out / "metrics" / "shap_importance.csv", index=False)
        shap.summary_plot(shap_values, features=expl_sample, feature_names=prep.get_feature_names_out(), show=False, max_display=20)
        plt.tight_layout(); plt.savefig(root_out / "figures" / "shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()
        _save_json(root_models / "explainability.json", {"method": "SHAP", "status": "computed", "causal": False})
    except Exception as exc:
        _save_json(root_models / "explainability.json", {"method": "SHAP", "status": "unavailable",
                    "reason": f"{type(exc).__name__}: {exc}", "fallback": "Validation permutation importance saved."})
    (root_out / "reports" / "research_summary.md").write_text(_summary(report, temporal, drift, importance, enhanced_scores))
    del Xte, Xcombined, ycombined, feature_explain_sample
    gc.collect()
    return report


def _summary(report, temporal, drift, importance, enhanced_scores):
    first, last = temporal.iloc[0], temporal.iloc[-1]
    recall_change = None if pd.isna(first.recall) or pd.isna(last.recall) else float(last.recall - first.recall)
    return "\n".join([
        "# Time-aware synthetic AML results", "",
        f"This run analyzed {report['rows']:,} rows from the supplied IBM synthetic AML file. The file scan measured {report['positive_count']:,} laundering labels ({report['positive_rate']:.4%}).",
        f"Observed source timestamps span {report['timestamp_start']} through {report['timestamp_end']}.",
        f"The validation-selected classifier was **{report['selected_model']}**, selected by validation PR-AUC.",
        "", "## Final chronological test", "", "```json", json.dumps(report["historical_test"], indent=2), "```",
        "", "## Retraining comparison", "", "```json", json.dumps(report["retrained_test"], indent=2), "```",
        "", "## Baseline and prior-account features", "", "```json", json.dumps(enhanced_scores, indent=2), "```",
        "", "## Sequential test windows", "", temporal.to_markdown(index=False),
        f"Across the five sampled test windows, the first-to-last recall difference was {recall_change if recall_change is not None else 'not defined'}.",
        "", "## Drift", "", f"Computed {drift['feature'].nunique() if len(drift) else 0} feature distribution comparisons per test window. Feature drift is not, by itself, evidence of concept drift.",
        "", "## Highest validation permutation importance", "", importance.head(15).to_markdown(index=False),
        "", "Permutation importance and SHAP contributions describe model attribution, not causal effects.",
        "The dataset is synthetic and covers one simulated month; results do not establish performance on real financial transactions.", ""])


def main():
    source_default = "/Users/ashu/Downloads/AML-Data-Public/Dataset_A-45M_Transactions (Feb 2021)/trans_3000p2_list.txt.bz2"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default=source_default, help="Path to the supplied .bz2 AML transaction file")
    p.add_argument("--parquet-dir", default="data/processed/aml_parts")
    p.add_argument("--sorted-path", default="data/processed/aml_sorted.parquet")
    p.add_argument("--train-rows", type=int, default=1_000_000)
    p.add_argument("--validation-rows", type=int, default=500_000)
    p.add_argument("--test-rows", type=int, default=500_000)
    p.add_argument("--no-tune", action="store_true")
    p.add_argument("--skip-prepare", action="store_true", help="Reuse already prepared parquet files")
    args = p.parse_args()
    result = run(args.source, parquet_dir=args.parquet_dir, sorted_path=args.sorted_path,
                 train_rows=args.train_rows, validation_rows=args.validation_rows,
                 test_rows=args.test_rows, tune=not args.no_tune, prepare=not args.skip_prepare)
    print(json.dumps({"rows": result["rows"], "positive_count": result["positive_count"],
                      "selected_model": result["selected_model"], "test": result["historical_test"]}, indent=2))


if __name__ == "__main__":
    main()
