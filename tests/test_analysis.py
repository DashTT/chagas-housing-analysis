import hashlib
import json
import os
import re
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split

from chagas_analysis.__main__ import main
from chagas_analysis.classification import (
    evaluate_models, screening_capacity, select_threshold,
)
from chagas_analysis.clustering import analyze_profiles, binary_k_modes, summarize_clusters
from chagas_analysis.data import (
    BOOLEAN_FEATURES,
    CODE_FEATURES,
    TARGET_COLUMN,
    load_questionnaire,
    prepare_data,
)
from chagas_analysis.audit import CAPACITY, RESULTS, audit, unique_count


def make_questionnaire(rows=120):
    """Test the input schema with independent binary fields and alternating labels."""
    rng = np.random.default_rng(7)
    fields = {name: rng.choice(["VERDADERO", "FALSO"], rows) for name in BOOLEAN_FEATURES}
    for name, (_, positive, allowed) in CODE_FEATURES.items():
        fields[name] = rng.choice([min(positive), min(allowed - positive)], rows)
    fields[TARGET_COLUMN] = np.where(np.arange(rows) % 2, "Positiva", "Negativa")
    return pd.DataFrame(fields)


class DocumentationTests(unittest.TestCase):
    def test_study_question_historical_results_and_credits(self):
        root = Path(__file__).resolve().parents[1]
        readme = (root / "README.md").read_text(encoding="utf-8")
        intro, methods, results = readme.split("\n## ", 2)
        self.assertTrue(intro.startswith(
            "# Chagas and housing conditions in rural Ecuador\n\n"
            "**If a team can’t visit every home, what can a housing survey tell us "
            "about where to start?**"
        ))
        for item in ("2005", "Loja", TARGET_COLUMN, "www.who.int/"):
            self.assertIn(item, intro)
        self.assertNotRegex(intro, r"40%|\b(76|85)\b")
        self.assertIn("40%", methods)
        self.assertIn("local_file_modified_utc", readme)
        self.assertIn("lowercase `.json`", readme)
        historical = results.split("## Check the Loja results offline")[0]
        self.assertIn("python -m chagas_analysis.audit", readme)
        self.assertNotIn("--demo", readme)
        for line in RESULTS.read_text(encoding="utf-8").splitlines()[1:]:
            name, flagged, recall, precision, auc = line.split(",")
            if name == "SVM":
                name += ", selected on validation"
            self.assertIn(f"| {name} | {flagged}% | {recall} | {precision} | {auc} |", historical)
        for item in ("previous evaluation", "1,000", "960", "85 of 192", "76", "0.602"):
            self.assertIn(item, historical)
        for author in ("Juan Sebastián Andrade Salazar", "David Mateo Escobar Zambrano",
                       "Nathaly Melisa Villenas Córdoba"):
            self.assertIn(author, readme)
        for link in re.findall(r"\]\(([^)]+)\)", readme):
            if not link.startswith("https://"):
                self.assertTrue((root / link).is_file(), link)


class DataTests(unittest.TestCase):
    def test_digest_version_and_rows_share_one_snapshot(self):
        raw = make_questionnaire(30)
        original = raw.to_csv(index=False).encode("utf-8")
        sha256 = hashlib.sha256
        with TemporaryDirectory() as directory:
            source = Path(directory) / "input.csv"
            source.write_bytes(original)
            os.utime(source, (1704067200, 1704067200))

            def rewrite_after_hash(snapshot):
                digest = sha256(snapshot)
                source.write_bytes(b"replaced before parsing")
                return digest

            with patch("chagas_analysis.data.hashlib.sha256", side_effect=rewrite_after_hash):
                prepared = load_questionnaire(source)
            self.assertEqual(source.read_bytes(), b"replaced before parsing")
            self.assertEqual(prepared.source_sha256, sha256(original).hexdigest())
            self.assertEqual(prepared.local_file_modified_utc, "2024-01-01T00:00:00+00:00")
            self.assertEqual(prepared.quality, prepare_data(raw).quality)

    def test_multiple_issues_count_each_reason_but_exclude_a_row_once(self):
        raw = make_questionnaire(30).astype(object)
        raw.loc[0, "A5 Escusado de uso exclusivo del hogar"] = "  "
        raw.loc[0, "E2. Donde"] = 9
        raw.loc[0, TARGET_COLUMN] = "unrecognized"
        raw.loc[1, "B1 Zinc"] = "unrecognized"
        raw.loc[1, "F1. Ratones"] = ""
        raw.loc[1, TARGET_COLUMN] = None
        raw.loc[2, "E2. Donde"] = 0
        raw.loc[2, "B1 Zinc"] = " Verdadero "
        raw.loc[2, TARGET_COLUMN] = " POSITIVA "
        prepared = prepare_data(raw)
        quality = prepared.quality
        self.assertEqual(quality["excluded_rows"], 2)
        self.assertEqual(quality["included_rows"], 28)
        self.assertEqual(quality["missing_feature_values"], {
            "private_toilet": 1, "frequent_mice": 1,
        })
        self.assertEqual(quality["invalid_feature_values"], {
            "roof_zinc": 1, "chicken_pen_codes_1_to_3": 1,
        })
        self.assertEqual(quality["invalid_target_rows"], 1)
        self.assertEqual(quality["missing_target_rows"], 1)
        self.assertEqual(quality["unrecognized_or_missing_target_rows"], 2)
        self.assertEqual(prepared.features.loc[0, "chicken_pen_codes_1_to_3"], 0)
        self.assertEqual(prepared.features.loc[0, "roof_zinc"], 1)
        self.assertEqual(prepared.target[0], 1)

    def test_uses_only_selected_fields_and_validates_missing_values(self):
        raw = make_questionnaire(30)
        raw["unrelated_identifier"] = "EXAMPLE"
        raw["unrelated_coordinate"] = 42.0
        raw.loc[0, next(iter(BOOLEAN_FEATURES))] = None
        raw.loc[1, next(iter(CODE_FEATURES))] = 999
        raw.loc[2, TARGET_COLUMN] = "unknown"
        prepared = prepare_data(raw)
        self.assertEqual(prepared.features.shape, (27, 38))
        self.assertEqual(prepared.quality["excluded_rows"], 3)
        self.assertNotIn("unrelated_identifier", prepared.features)
        self.assertNotIn("unrelated_coordinate", prepared.features)
        self.assertTrue(prepared.features.isin([0, 1]).all().all())

    def test_rejects_missing_required_column(self):
        with self.assertRaisesRegex(ValueError, "Missing questionnaire fields"):
            prepare_data(make_questionnaire().drop(columns=TARGET_COLUMN))


class ModelTests(unittest.TestCase):
    def test_binary_modes_find_distinct_profiles(self):
        samples = np.array([[0, 0], [0, 0], [1, 1], [1, 1]], dtype=np.uint8)
        labels, cost = binary_k_modes(samples, k=2, seed=42)
        self.assertEqual(cost, 0)
        self.assertEqual(len(np.unique(labels)), 2)

    def test_threshold_respects_validation_budget(self):
        target = np.array([0, 1, 1, 0, 0])
        probabilities = np.array([0.1, 0.9, 0.8, 0.7, 0.2])
        threshold = select_threshold(target, probabilities, screening_budget=0.4)
        self.assertEqual(threshold, 0.8)
        self.assertLessEqual((probabilities >= threshold).mean(), 0.4)

    def test_whole_home_capacity_and_ties(self):
        self.assertEqual(screening_capacity(192, 0.4), 76)
        self.assertEqual(screening_capacity(100, 0.29), 29)
        self.assertEqual(screening_capacity(72, 0.4), 28)
        scores = np.array([0.9, 0.9, 0.3, 0.1])
        for limit in (0.01, 0.4):
            threshold = select_threshold([1, 0, 1, 0], scores, limit)
            self.assertGreater(threshold, scores.max())

    def test_shared_stratified_split_and_selection_before_holdout(self):
        prepared = prepare_data(make_questionnaire())
        x, y = prepared.features, prepared.target
        train, rest = train_test_split(x.index, test_size=0.4, random_state=42, stratify=y)
        validation, test = train_test_split(
            rest, test_size=0.5, random_state=42, stratify=y.loc[rest]
        )

        def scores(indices, correct):
            probability = np.where(y.loc[indices] == 1, 0.8, 0.2)
            if not correct:
                probability = np.where(y.loc[indices] == 1, 0.4, 0.6)
            return np.column_stack((1 - probability, probability))

        # The forest wins validation and loses on test. Switching would leak test labels.
        forest, network, svm = Mock(), Mock(), Mock()
        for model in (forest, network, svm):
            model.predict_proba.side_effect = [
                scores(validation, model is forest), scores(test, model is not forest)
            ]
        with (
            patch("chagas_analysis.classification.RandomForestClassifier", return_value=forest),
            patch("chagas_analysis.classification.make_pipeline", side_effect=[network, svm]),
        ):
            report = evaluate_models(x, y, 42, 0.4)

        for model in (forest, network, svm):
            self.assertTrue(model.fit.call_args.args[0].index.equals(train))
            first, second = model.predict_proba.call_args_list
            self.assertTrue(first.args[0].index.equals(validation))
            self.assertTrue(second.args[0].index.equals(test))
        self.assertEqual(report["selected_by_validation"], "random_forest")
        self.assertEqual(report["models"]["random_forest"]["test"]["recall"], 0)
        self.assertEqual(report["models"]["neural_network"]["test"]["recall"], 1)

    def test_models_use_one_split_and_report_valid_metrics(self):
        prepared = prepare_data(make_questionnaire())
        result = evaluate_models(prepared.features, prepared.target, 42, 0.4)
        self.assertEqual(result["split_rows"], {"train": 72, "validation": 24, "test": 24})
        self.assertIn(result["selected_by_validation"], result["models"])
        for model in result["models"].values():
            self.assertLessEqual(model["validation"]["screening_share"], 0.4)
            self.assertEqual(model["test"]["threshold"], model["validation"]["threshold"])
            for part in ("validation", "test"):
                metrics = model[part]
                self.assertEqual(metrics["screening_capacity"], 9)
                self.assertEqual(metrics["flagged_rows"] / 24, metrics["screening_share"])
                self.assertEqual(
                    metrics["true_positives"] / metrics["positive_rows"], metrics["recall"]
                )
            for metric in ("recall", "precision", "roc_auc", "average_precision"):
                self.assertGreaterEqual(model["test"][metric], 0.0)
                self.assertLessEqual(model["test"][metric], 1.0)

    def test_clustering_uses_method_specific_distances(self):
        prepared = prepare_data(make_questionnaire(180))
        with patch("chagas_analysis.clustering.silhouette_score", wraps=silhouette_score) as score:
            report = analyze_profiles(prepared.features, prepared.target, 42)
        self.assertEqual(len(report["candidates"]), 16)
        self.assertIn("hamming", report["best_by_distance"])
        self.assertIn("jaccard", report["best_by_distance"])
        scored = [c for c in report["candidates"] if c["silhouette"] is not None]
        for candidate, call in zip(scored, score.call_args_list, strict=True):
            expected = "hamming" if candidate["method"] == "binary_k_modes" else "jaccard"
            self.assertEqual(candidate["distance"], expected)
            self.assertEqual(call.kwargs["metric"], "precomputed")
            matrix = squareform(pdist(prepared.features.to_numpy(bool), metric=expected))
            np.testing.assert_allclose(call.args[0], matrix)
        reversed_labels = analyze_profiles(prepared.features, 1 - prepared.target, 42)
        self.assertEqual(reversed_labels["candidates"], report["candidates"])

    def test_profiles_suppress_small_groups_and_rare_outcomes(self):
        prepared = prepare_data(make_questionnaire(99))
        labels = np.repeat([0, 1, 2, 3], [24, 25, 25, 25])
        prepared.target[:] = 0
        for label, positives in enumerate([10, 4, 21, 5]):
            prepared.target.iloc[np.flatnonzero(labels == label)[:positives]] = 1
        profiles = summarize_clusters(prepared.features, prepared.target, labels)
        self.assertEqual(profiles[0], {"cluster": 0, "size": 24})
        self.assertNotIn("positive_rate", profiles[1])
        self.assertNotIn("positive_rate", profiles[2])
        self.assertEqual(profiles[3]["positive_rate"], 0.2)


class CliTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "private_input.csv"
        self.output = Path(directory.name) / "reports" / "aggregate.json"

    def run_cli(self, *args, error=None):
        stdout, stderr = StringIO(), StringIO()
        with (
            patch.object(sys, "argv", ["chagas_analysis", *map(str, args)]),
            redirect_stdout(stdout), redirect_stderr(stderr),
        ):
            if error is None:
                main()
            else:
                with self.assertRaises(SystemExit) as failure:
                    main()
                self.assertEqual(failure.exception.code, 2)
        if error:
            self.assertEqual(stdout.getvalue(), "")
            self.assertIn(error, stderr.getvalue())
            self.assertNotIn("private_", stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())
        else:
            self.assertEqual(stderr.getvalue(), "")
        return stdout.getvalue()

    def test_audit_uses_only_the_standard_library(self):
        result = subprocess.run(
            [sys.executable, "-S", "-m", "chagas_analysis.audit"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(result.stderr, "")
        self.assertIn("SVM: 85 flagged (+9 vs. capacity), 11/20", result.stdout)
        self.assertEqual(CAPACITY, 76)
        self.assertEqual(audit(), {
            "SVM": (85, 11, 20), "Random forest": (81, 12, 20),
            "Neural network": (84, 10, 20),
        })

    def test_no_inference_from_impossible_or_ambiguous_rates(self):
        from decimal import Decimal
        for rate in ("0.0001", "0.1"):
            with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "one integer"):
                unique_count(range(1, 101), lambda n: Decimal(n) / 100, rate)

    def test_audit_rejects_inconsistent_holdout_totals(self):
        changed = RESULTS.read_text(encoding="utf-8").replace("0.500", "0.400")
        self.source.write_text(changed, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Inconsistent positive totals"):
            audit(self.source)

    def test_analysis_requires_a_source(self):
        self.run_cli(error="--data")
        self.run_cli("--demo", error="--data")
        self.assertFalse(self.output.exists())

    def test_custom_parameters_apply_to_the_local_file(self):
        make_questionnaire().to_csv(self.source, index=False)
        payload = self.run_cli("--data", self.source, "--seed", 41, "--screening-budget", 0.25)
        report = json.loads(payload)
        self.assertEqual(report["classification"]["seed"], 41)
        self.assertEqual(report["classification"]["validation_screening_budget"], 0.25)

    def test_local_csv_uses_selected_fields_and_keeps_provenance_private(self):
        raw = make_questionnaire()
        raw.insert(0, "private_identifier", "private_value")
        raw["private_coordinates"] = "123.456789,-98.765432"
        raw.loc[0, "B1 Zinc"] = "private_bad_response"
        raw.loc[0, TARGET_COLUMN] = ""
        raw.to_csv(self.source, index=False, encoding="utf-8-sig")
        os.utime(self.source, (1704067200, 1704067200))
        self.assertEqual(self.run_cli("--data", self.source, "--output", self.output), "")
        payload = self.output.read_text(encoding="utf-8")
        report = json.loads(payload)
        self.assertEqual(report["input"], "authorized_local_questionnaire")
        self.assertEqual(len(report["clustering"]["candidates"]), 16)
        self.assertEqual(report["quality"], prepare_data(raw).quality)
        self.assertEqual(report["quality"]["included_rows"], 119)
        self.assertEqual(report["provenance"]["schema_version"], 1)
        self.assertEqual(report["provenance"]["local_file_modified_utc"],
                         "2024-01-01T00:00:00+00:00")
        self.assertEqual(report["provenance"]["source_sha256"],
                         hashlib.sha256(self.source.read_bytes()).hexdigest())
        for forbidden in (
            "private_identifier", "private_value", "private_coordinates", "private_bad_response",
            "123.456789", "-98.765432", self.source.name, self.source.parent.name,
        ):
            self.assertNotIn(forbidden, payload)

    def test_invalid_source_stops_without_a_report_or_fallback(self):
        self.run_cli("--data", self.source, "--output", self.output, error="not found")
        raw = make_questionnaire(30)
        raw[TARGET_COLUMN] = "Negativa"
        raw.loc[:8, TARGET_COLUMN] = "Positiva"
        sample = raw.to_csv(index=False, lineterminator="\n")
        header, body = sample.split("\n", 1)
        cases = [
            ("", "no header"),
            (raw.drop(columns=TARGET_COLUMN).to_csv(index=False), "Missing questionnaire"),
            (header + "," + TARGET_COLUMN, "Duplicate questionnaire"),
            (header + "\nprivate_response", "row width"),
            (header + "\nprivate_response," + body, "row width"),
            (header + '\n"private_unclosed', "well-formed"),
            (sample, "ten observations"),
        ]
        for source, expected in cases:
            with self.subTest(expected=expected):
                self.source.write_text(source, encoding="utf-8", newline="")
                self.run_cli("--data", self.source, "--output", self.output, error=expected)
                self.assertFalse(self.output.exists())

    def test_output_must_preserve_the_input_and_previous_reports_on_error(self):
        source = make_questionnaire().to_csv(index=False).encode("utf-8")
        self.source.write_bytes(source)
        self.run_cli("--data", self.source, "--output", self.source, error="cannot overwrite")
        self.assertEqual(self.source.read_bytes(), source)
        self.output.parent.mkdir()
        self.output.write_text("previous report", encoding="utf-8")
        with patch.object(Path, "replace", side_effect=PermissionError):
            self.run_cli("--data", self.source, "--output", self.output, error="Cannot write")
        self.assertEqual(self.output.read_text(encoding="utf-8"), "previous report")
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])

    def test_network_paths_rejected_before_io(self):
        with (
            patch.object(Path, "open") as opened,
            patch.object(Path, "exists") as probed,
            patch.object(Path, "mkdir") as created,
            patch("chagas_analysis.__main__.NamedTemporaryFile") as temporary,
        ):
            for path in (r"\\private_host\share\input.csv", "//private_host/share/input.csv",
                         "https://private_host/input.csv"):
                with self.subTest(path=path):
                    self.run_cli("--data", path, error="local file path")
                    self.run_cli("--data", self.source, "--output", path + ".json", error="local file path")
            opened.assert_not_called()
            probed.assert_not_called()
            created.assert_not_called()
            temporary.assert_not_called()

    def test_non_json_destinations_are_preserved(self):
        for name in ("README.md", "aggregate.txt", "aggregate.JSON"):
            with self.subTest(name=name):
                destination = self.source.with_name(name)
                destination.write_bytes(b"preserve this")
                self.run_cli("--data", self.source, "--output", destination, error="lowercase .json")
                self.assertEqual(destination.read_bytes(), b"preserve this")

    def test_budget_precision_loss_stops_before_analysis(self):
        with patch("chagas_analysis.__main__.build_report") as build:
            for value in ("0.49999999999999999", "0.399999999999999999"):
                with self.subTest(value=value):
                    self.run_cli("--data", self.source, "--screening-budget", value, error="lose precision")
            build.assert_not_called()

    def test_rejects_invalid_parameters(self):
        for option, value in (("--seed", -1), ("--screening-budget", 0),
                              ("--screening-budget", "nan"), ("--screening-budget", 1.1)):
            with self.subTest(option=option, value=value):
                self.run_cli("--data", self.source, option, value, error=option + " must")


if __name__ == "__main__":
    unittest.main()
