"""Script version of 04_ML.ipynb: data structure, training data, and feature exclusion tests.

The tests run in this order, and each one uses the best result of the one before:
1. Data structure: multi-class versus two-step classification.
2. Training data: balanced subsample versus all training data with class weights,
   each with and without prior correction.
3. Feature exclusion: remove one variable at a time, for the current/24 h/48 h
   change features and for the raw 48-hour history.

Every choice is made on the validation set, and test scores are never used to
choose. Differences are checked with a storm-level paired bootstrap of the
validation set. Tables are printed and saved to data/processed/ml_results/,
figures to data/processed/ml_results/figures/, and the chosen options to
selected_options.json for 05_ML_results.ipynb.

Run from the project folder: python 04_ML.py
"""

import json

import matplotlib

matplotlib.use("Agg")  # no display in batch jobs; figures are saved instead

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt

import models

# Validation metric used to choose hyperparameters and test winners.
# Alternatives: "mcc" or "brier" (lower is better).
METRIC = "macro_f1"
# Tune hyperparameters separately for every case (slower but fair). False reuses
# the hyperparameters of the first case in each test.
RETUNE_EACH_CASE = True
# Storm-level bootstrap draws and the confidence level of reported intervals.
N_BOOTSTRAP = 1000
LEVEL = 0.9
# Keep a variable when the bootstrap probability that it helps is at least this.
IMPORTANCE_CONFIDENCE = 0.8
# Training data and features for Test 1, before the later tests choose them.
BASE_TRAINING = "balanced subsample"
BASE_FEATURES = "all"

FIGURE_DIR = models.RESULTS_DIR / "figures"
figure_name = "figure"
figure_count = 0


def save_figure(*args, **kwargs):
    """Replace plt.show so the plots made in models.py are saved as PNG files."""
    global figure_count
    figure_count += 1
    path = FIGURE_DIR / f"{figure_count:02d}_{figure_name}.png"
    plt.gcf().savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"Saved {path}", flush=True)


plt.show = save_figure


def show(table, title=None):
    """Print a table in full."""
    if title:
        print(f"\n{title}")
    print(table.round(3).to_string(), flush=True)


def heading(text):
    print(f"\n{'=' * 80}\n{text}\n{'=' * 80}", flush=True)


def print_scores(results, title):
    for metric in (METRIC, "brier"):
        for split in ("val", "test"):
            show(models.score_table(results, metric, split), f"{title}: {metric} ({split})")


if __name__ == "__main__":
    np.random.seed(models.SEED)
    torch.manual_seed(models.SEED)
    models.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Device: {models.device}")
    print(f"METRIC={METRIC}, RETUNE_EACH_CASE={RETUNE_EACH_CASE}, N_BOOTSTRAP={N_BOOTSTRAP}, "
          f"LEVEL={LEVEL}, IMPORTANCE_CONFIDENCE={IMPORTANCE_CONFIDENCE}")

    # ------------------------------------------------------------------
    heading("Load Data")
    data = models.load_all_splits()
    columns = data["train"][0].columns
    x_val_frame, y_val = data["val"]
    val_storms = models.storm_ids(x_val_frame)
    print("Variables:", list(models.VARIABLES))
    for version in ("raw", "change", "all"):
        print(f"{version} features: {len(models.feature_columns(columns, version))}")
    print("Missing values per split:", {s: int(x.isna().sum().sum()) for s, (x, _) in data.items()})
    print(f"Validation storms: {len(np.unique(val_storms))}")
    show(models.class_counts(data), "Class counts")

    # ------------------------------------------------------------------
    heading("Test 1: Data Structure")
    base_config = models.TRAINING_CONFIGS[BASE_TRAINING]
    base_columns = models.feature_columns(columns, BASE_FEATURES)
    x_val = models.split_arrays(data, "val", base_columns)[0]
    frames, structure_preds = [], {}
    first_params = None
    for structure in ("multiclass", "two-step"):
        results, fitted, params = models.run_experiment(
            data, base_columns, base_config, structure, structure=structure, metric=METRIC,
            params=None if RETUNE_EACH_CASE else first_params)
        first_params = first_params or params
        frames.append(results)
        structure_preds[structure] = models.predictions(fitted, x_val)
    structure_results = pd.concat(frames, ignore_index=True)
    structure_results.to_csv(models.RESULTS_DIR / "test1_structure.csv", index=False)
    print_scores(structure_results, "Test 1")
    show(models.bootstrap_comparison(structure_preds, y_val, val_storms, "multiclass",
                                     METRIC, N_BOOTSTRAP, LEVEL),
         f"Storm bootstrap of val {METRIC}")
    STRUCTURE = models.best_experiment(structure_results, METRIC)
    print(f"\nBest structure: {STRUCTURE}")

    # ------------------------------------------------------------------
    heading("Test 2: Training Data")
    # With RETUNE_EACH_CASE, the prior-corrected cases are tuned on their corrected
    # validation score; otherwise the uncorrected models' probabilities are rescaled.
    val_prior = models.class_prior(y_val)
    frames, training_preds = [], {}
    for name in ("balanced subsample", "all training data, class weighted"):
        for corrected in (False, True):
            label = name + (" + prior correction" if corrected else "")
            if corrected and not RETUNE_EACH_CASE:
                fitted = models.with_prior_correction(fitted, val_prior)
                results = models.evaluate_fitted(fitted, data, base_columns, label)
            else:
                results, fitted, _ = models.run_experiment(
                    data, base_columns, models.TRAINING_CONFIGS[label], label,
                    structure=STRUCTURE, metric=METRIC)
            frames.append(results)
            training_preds[label] = models.predictions(fitted, x_val)
    training_results = pd.concat(frames, ignore_index=True)
    training_results.to_csv(models.RESULTS_DIR / "test2_training_data.csv", index=False)
    print_scores(training_results, "Test 2")
    show(models.bootstrap_comparison(training_preds, y_val, val_storms, "balanced subsample",
                                     METRIC, N_BOOTSTRAP, LEVEL),
         f"Storm bootstrap of val {METRIC}")
    TRAINING = models.best_experiment(training_results, METRIC)
    config = models.TRAINING_CONFIGS[TRAINING]
    print(f"\nBest training data: {TRAINING}")
    print(config)

    # ------------------------------------------------------------------
    heading("Test 3: Feature Exclusion")
    exclusion = {}
    titles = {"change": "Feature exclusion: current, 24 h, and 48 h change",
              "raw": "Feature exclusion: raw 48-hour history"}
    for version in ("change", "raw"):
        print(f"\nVersion: {version}")
        results, importance, _ = models.feature_exclusion_test(
            data, version, config, structure=STRUCTURE, metric=METRIC,
            retune=RETUNE_EACH_CASE, n_boot=N_BOOTSTRAP, level=LEVEL)
        results.to_csv(models.RESULTS_DIR / f"test3_exclusion_{version}.csv", index=False)
        importance.to_csv(models.RESULTS_DIR / f"test3_importance_{version}.csv")
        show(importance, f"Importance ({version})")
        figure_name = f"test3_exclusion_{version}"
        models.plot_exclusion(importance, titles[version], METRIC)
        exclusion[version] = (results, importance)

    # Rank variables by the bootstrap probability that they help, in each version.
    ranking = pd.DataFrame({
        "change P(helps)": exclusion["change"][1][("bootstrap", "p_better")],
        "change val drop": exclusion["change"][1][("bootstrap", "mean")],
        "raw P(helps)": exclusion["raw"][1][("bootstrap", "p_better")],
        "raw val drop": exclusion["raw"][1][("bootstrap", "mean")],
    })
    ranking["mean P(helps)"] = ranking[["change P(helps)", "raw P(helps)"]].mean(axis=1)
    ranking = ranking.sort_values("mean P(helps)", ascending=False)
    ranking.to_csv(models.RESULTS_DIR / "test3_ranking.csv")
    show(ranking, "Variable ranking")

    # Use the version with the better all-variable validation score. Keep the
    # variables that help with probability >= IMPORTANCE_CONFIDENCE.
    version_scores = {
        version: models.score_table(results, METRIC).loc["all features", "mean"]
        for version, (results, _) in exclusion.items()
    }
    pick = max if models.higher_is_better(METRIC) else min
    FEATURE_VERSION = pick(version_scores, key=version_scores.get)
    helpful = models.important_variables(exclusion[FEATURE_VERSION][1], IMPORTANCE_CONFIDENCE)
    # Keep VARIABLES order so the same variables always give the same columns.
    VARIABLES = [v for v in models.VARIABLES if v in helpful] or list(models.VARIABLES)
    print(f"\nAll-variable val {METRIC}: {version_scores}")
    print(f"Best version: {FEATURE_VERSION}")
    print(f"Variables with P(helps) >= {IMPORTANCE_CONFIDENCE}: {VARIABLES}")

    # Retrain with those variables and compare with all variables. Keep the smaller
    # set unless all variables are better with probability >= IMPORTANCE_CONFIDENCE.
    all_columns = models.feature_columns(columns, FEATURE_VERSION)
    selected_columns = models.feature_columns(columns, FEATURE_VERSION, VARIABLES)
    final_results, final_models, final_params = models.run_experiment(
        data, selected_columns, config, "selected variables", structure=STRUCTURE, metric=METRIC)
    if len(VARIABLES) < len(models.VARIABLES):
        all_results, all_models, all_params = models.run_experiment(
            data, all_columns, config, "all variables", structure=STRUCTURE, metric=METRIC)
        check_preds = {
            "selected variables": models.predictions(
                final_models, models.split_arrays(data, "val", selected_columns)[0]),
            "all variables": models.predictions(
                all_models, models.split_arrays(data, "val", all_columns)[0]),
        }
        check = models.bootstrap_comparison(check_preds, y_val, val_storms, "selected variables",
                                            METRIC, N_BOOTSTRAP, LEVEL)
        show(models.score_table(pd.concat([final_results, all_results]), METRIC),
             f"Selected versus all variables: val {METRIC}")
        show(check, f"Storm bootstrap of val {METRIC}")
        if check.loc["all variables", "p_better"] >= IMPORTANCE_CONFIDENCE:
            print("All variables are reliably better; carry all variables forward.")
            VARIABLES, selected_columns = list(models.VARIABLES), all_columns
            final_results, final_models, final_params = all_results, all_models, all_params
    print(f"Features carried forward ({len(selected_columns)}): {selected_columns}")

    # ------------------------------------------------------------------
    heading("Final Model Comparison")
    print(f"Structure: {STRUCTURE}")
    print(f"Training data: {TRAINING}")
    print(f"Features: {FEATURE_VERSION} version of {VARIABLES}")
    for kind, params in final_params.items():
        print(f"{kind}: {params}")

    summary_cols = ["accuracy", "mcc", "macro_precision", "macro_recall", "macro_f1", "brier"]
    show(final_results.set_index(["split", "model"])[summary_cols], "Summary metrics")

    x_test_frame, y_test = data["test"]
    x_test = models.split_arrays(data, "test", selected_columns)[0]
    show(models.bootstrap_metric_table(final_models, x_test, y_test, models.storm_ids(x_test_frame),
                                       n_boot=N_BOOTSTRAP, level=LEVEL),
         "Test metrics with storm-level bootstrap intervals")

    per_class = [f"{m}_{k}" for k in range(models.NUM_CLASSES)
                 for m in ("precision", "recall", "f1")]
    show(final_results[final_results["split"] == "test"].set_index("model")[per_class],
         "Per-class test metrics")

    for split in ("val", "test"):
        figure_name = f"final_metrics_{split}"
        models.plot_metric_comparison(final_results, split=split)
    figure_name = "final_confusion_test"
    models.plot_confusion_matrices(final_models, x_test, y_test, title="test")
    figure_name = "final_pr_curves_test"
    models.plot_pr_curves(final_models, x_test, y_test, classes=(1, 2), title="test")
    figure_name = "final_mlp_loss"
    models.plot_mlp_history(final_models["MLP"])

    # Save the results and the chosen options for 05_ML_results.ipynb.
    final_results.round(4).to_csv(models.RESULTS_DIR / "final_comparison.csv", index=False)
    choices = {"structure": STRUCTURE, "training": TRAINING, "feature_version": FEATURE_VERSION,
               "variables": VARIABLES, "metric": METRIC, "hyperparameters": final_params}
    with open(models.RESULTS_DIR / "selected_options.json", "w") as file:
        json.dump(choices, file, indent=2)
    print(json.dumps(choices, indent=2))
    print(f"Saved results to {models.RESULTS_DIR}")
