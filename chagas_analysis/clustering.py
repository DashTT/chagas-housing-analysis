"""Unsupervised housing profiles using binary k-modes and Jaccard distances."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import silhouette_score


def binary_k_modes(
    samples: np.ndarray,
    k: int,
    seed: int,
    restarts: int = 5,
    max_iterations: int = 100,
) -> tuple[np.ndarray, int]:
    """Minimize binary mismatches using discrete modes and seeded restarts."""
    unique = np.unique(samples, axis=0)
    if len(unique) < k:
        raise ValueError("Too few unique feature patterns for this cluster count.")

    generator = np.random.default_rng(seed)
    best_labels = None
    best_cost = np.inf
    for _ in range(restarts):
        modes = unique[generator.choice(len(unique), size=k, replace=False)].copy()
        for _ in range(max_iterations):
            distances = (samples[:, None, :] != modes[None, :, :]).sum(axis=2)
            labels = distances.argmin(axis=1)
            if len(np.unique(labels)) != k:
                break
            next_modes = np.array([
                (samples[labels == index].mean(axis=0) > 0.5).astype(np.uint8)
                for index in range(k)
            ])
            if np.array_equal(modes, next_modes):
                cost = int(distances[np.arange(len(samples)), labels].sum())
                if cost < best_cost:
                    best_labels, best_cost = labels.copy(), cost
                break
            modes = next_modes

    if best_labels is None:
        raise ValueError(f"No stable, nonempty {k}-cluster solution found.")
    return best_labels, int(best_cost)


def summarize_clusters(
    features: pd.DataFrame,
    target: pd.Series,
    labels: np.ndarray,
) -> list[dict]:
    """Describe aggregate profiles and suppress small-group characteristics."""
    summaries = []
    for label in np.unique(labels):
        mask = labels == label
        size = int(mask.sum())
        summary = {"cluster": int(label), "size": size}
        if size >= 25:
            subgroup = features.loc[mask]
            enrichment = subgroup.mean() - features.mean()
            top = enrichment[enrichment > 0].nlargest(3)
            positive = int(target.loc[mask].sum())
            summary["enriched_features"] = {
                name: round(float(value), 4) for name, value in top.items()
            }
            # Avoid exposing very small outcome counts.
            if positive >= 5 and size - positive >= 5:
                summary["positive_rate"] = round(positive / size, 4)
        summaries.append(summary)
    return summaries


def analyze_profiles(features: pd.DataFrame, target: pd.Series, seed: int) -> dict:
    """Compare candidate k-modes and hierarchical cluster configurations."""
    samples = features.to_numpy(np.uint8)
    candidate_counts = range(2, min(6, len(samples), len(np.unique(samples, axis=0)) + 1))
    if not candidate_counts:
        raise ValueError("Too few distinct observations for cluster analysis.")

    hamming = squareform(pdist(samples, metric="hamming"))
    jaccard_distances = pdist(samples.astype(bool), metric="jaccard")
    jaccard = squareform(jaccard_distances)
    records = []
    solutions = []

    for k in candidate_counts:
        try:
            labels, cost = binary_k_modes(samples, k, seed)
        except ValueError:
            records.append({
                "method": "binary_k_modes",
                "distance": "hamming",
                "requested_k": k,
                "actual_k": None,
                "silhouette": None,
                "status": "no_stable_nonempty_solution",
            })
            continue
        score = float(silhouette_score(hamming, labels, metric="precomputed"))
        record = {
            "method": "binary_k_modes",
            "distance": "hamming",
            "requested_k": k,
            "actual_k": k,
            "silhouette": round(score, 6),
            "mismatch_cost": cost,
        }
        records.append(record)
        solutions.append((score, record, labels))

    for method in ("single", "complete", "average"):
        tree = linkage(jaccard_distances, method=method)
        for k in candidate_counts:
            labels = fcluster(tree, t=k, criterion="maxclust") - 1
            actual = len(np.unique(labels))
            score = None
            if 2 <= actual < len(samples):
                score = float(silhouette_score(jaccard, labels, metric="precomputed"))
            record = {
                "method": f"hierarchical_{method}",
                "distance": "jaccard",
                "requested_k": k,
                "actual_k": actual,
                "silhouette": round(score, 6) if score is not None else None,
            }
            records.append(record)
            if score is not None:
                solutions.append((score, record, labels))

    # Compare methods using their own distance definitions. Outcome labels
    # are used only for description, never to fit or select a clustering.
    best_profiles = {}
    for distance in ("hamming", "jaccard"):
        matching = [entry for entry in solutions if entry[1]["distance"] == distance]
        if matching:
            _, record, labels = max(matching, key=lambda entry: entry[0])
            best_profiles[distance] = {
                "configuration": record,
                "profiles": summarize_clusters(features, target, labels),
            }

    return {"candidates": records, "best_by_distance": best_profiles}
