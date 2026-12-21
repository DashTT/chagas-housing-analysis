"""Evaluate household-screening models on one fixed holdout."""

from decimal import Decimal

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight


def screening_capacity(rows: int, screening_budget: float) -> int:
    """Round the share down to whole homes, avoiding e.g. 0.29 * 100 < 29."""
    if not 0 < screening_budget <= 1:
        raise ValueError("Screening budget must be in (0, 1].")
    return int(Decimal(str(screening_budget)) * rows)


def screening_metrics(target, probability, threshold, screening_budget) -> dict:
    """Return aggregate metrics from one set of probabilities."""
    prediction = probability >= threshold
    positive = np.asarray(target) == 1
    return {
        "threshold": float(threshold),
        "screening_capacity": screening_capacity(len(target), screening_budget),
        "flagged_rows": int(prediction.sum()),
        "positive_rows": int(positive.sum()),
        "true_positives": int((positive & prediction).sum()),
        "accuracy": float(accuracy_score(target, prediction)),
        "precision": float(precision_score(target, prediction, zero_division=0)),
        "recall": float(recall_score(target, prediction, zero_division=0)),
        "f1": float(f1_score(target, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(target, probability)),
        "average_precision": float(average_precision_score(target, probability)),
        "screening_share": float(prediction.mean()),
    }


def select_threshold(target, probability, screening_budget) -> float:
    """Maximize validation recall within the specified screening budget."""
    target = np.asarray(target)
    probability = np.asarray(probability)
    capacity = screening_capacity(len(target), screening_budget)

    thresholds = np.r_[np.unique(probability), np.nextafter(probability.max(), np.inf)]
    candidates = []
    for threshold in thresholds:
        prediction = probability >= threshold
        flagged = int(prediction.sum())
        if flagged <= capacity:
            true_positive = int((prediction & (target == 1)).sum())
            recall = true_positive / int((target == 1).sum())
            precision = true_positive / flagged if flagged else 0.0
            candidates.append((recall, precision, -flagged, float(threshold)))
    return max(candidates)[3]


def evaluate_models(
    features: pd.DataFrame,
    target: pd.Series,
    seed: int,
    screening_budget: float,
) -> dict:
    if target.value_counts().min() < 10 or target.nunique() != 2:
        raise ValueError("At least ten observations of each target class are required.")

    x_train, x_temp, y_train, y_temp = train_test_split(
        features, target, test_size=0.4, random_state=seed, stratify=target
    )
    x_validation, x_test, y_validation, y_test = train_test_split(
        x_temp, y_temp, test_size=0.5, random_state=seed, stratify=y_temp
    )
    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=10,
            class_weight="balanced", random_state=seed, n_jobs=1
        ),
        "neural_network": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(6, 3), learning_rate_init=0.005,
                max_iter=600, tol=0.0005, n_iter_no_change=25, random_state=seed
            ),
        ),
        "support_vector_machine": make_pipeline(
            StandardScaler(),
            SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced",
                random_state=seed),
        ),
    }

    results = {}
    for name, model in models.items():
        if name == "neural_network":
            weights = compute_sample_weight(class_weight="balanced", y=y_train)
            model.fit(x_train, y_train, mlpclassifier__sample_weight=weights)
        else:
            model.fit(x_train, y_train)

        validation_probability = model.predict_proba(x_validation)[:, 1]
        threshold = select_threshold(y_validation, validation_probability, screening_budget)
        results[name] = {
            "validation": screening_metrics(
                y_validation, validation_probability, threshold, screening_budget
            )
        }

    # Choose a model using validation metrics before evaluating the holdout.
    selected = max(results, key=lambda name: (
        results[name]["validation"]["recall"],
        results[name]["validation"]["precision"],
        results[name]["validation"]["average_precision"],
    ))
    for name, model in models.items():
        threshold = results[name]["validation"]["threshold"]
        probability = model.predict_proba(x_test)[:, 1]
        results[name]["test"] = screening_metrics(
            y_test, probability, threshold, screening_budget
        )

    return {
        "seed": seed,
        "validation_screening_budget": screening_budget,
        "split_rows": {
            "train": len(x_train),
            "validation": len(x_validation),
            "test": len(x_test),
        },
        "selected_by_validation": selected,
        "models": results,
    }
