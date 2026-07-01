import csv
import tempfile
import unittest
from pathlib import Path

from eeg_eval import (
    Event,
    aggregate_patient_results,
    bootstrap_ci,
    evaluate_patient_windows,
    evaluate_rows,
    event_report_rows,
    events_from_binary_labels,
    events_from_scores,
    parse_bool_label,
    score_patient,
    self_calibrated_threshold,
    threshold_grid,
    validate_csv_columns,
    write_event_report,
)


class EegEvalTests(unittest.TestCase):
    def test_events_from_scores_uses_consecutive_smoothing(self):
        scores = [0.1, 0.9, 0.95, 0.2, 0.8, 0.1, 0.99, 0.99, 0.99]
        events = events_from_scores(
            scores, threshold=0.75, window_seconds=4, consecutive_windows=2
        )
        self.assertEqual(events, [Event(8, 12), Event(28, 36)])

    def test_binary_labels_to_events(self):
        labels = [0, 1, 1, 0, 1]
        self.assertEqual(
            events_from_binary_labels(labels, window_seconds=2),
            [Event(2, 6), Event(8, 10)],
        )

    def test_patient_scoring_counts_detection_latency_and_false_alarms(self):
        result = score_patient(
            patient_id="siena01",
            predicted_events=[Event(12, 24), Event(80, 92)],
            true_events=[Event(10, 30)],
            recording_seconds=120,
        )
        self.assertEqual(result.detected, 1)
        self.assertEqual(result.predicted_events, 2)
        self.assertEqual(result.false_alarms, 1)
        self.assertEqual(result.latencies_s, (2,))
        self.assertAlmostEqual(result.sensitivity, 1.0)
        self.assertAlmostEqual(result.precision, 0.5)
        self.assertAlmostEqual(result.false_alarms_per_hour, 30.0)

    def test_self_calibration_threshold_and_grid(self):
        threshold = self_calibrated_threshold([1, 2, 3, 4, 5], top_fraction=0.2)
        self.assertAlmostEqual(threshold, 4.2)
        grid = threshold_grid([1, 2, 3, 4, 5], [0.2, 0.4])
        self.assertAlmostEqual(grid[0.2], 4.2)
        self.assertAlmostEqual(grid[0.4], 3.4)

    def test_evaluate_patient_windows_returns_full_state(self):
        evaluation = evaluate_patient_windows(
            patient_id="chb01",
            scores=[0.1, 0.9, 0.95, 0.2, 0.1],
            labels=[False, True, True, False, False],
            window_seconds=4,
            top_fraction=0.4,
            consecutive_windows=2,
        )
        self.assertEqual(evaluation.patient_id, "chb01")
        self.assertEqual(evaluation.true_events, (Event(4, 12),))
        self.assertEqual(evaluation.predicted_events, (Event(8, 12),))
        self.assertEqual(evaluation.result.detected, 1)

    def test_aggregate_and_bootstrap(self):
        results = [
            score_patient(
                patient_id="a",
                predicted_events=[Event(0, 10)],
                true_events=[Event(0, 12)],
                recording_seconds=3600,
            ),
            score_patient(
                patient_id="b",
                predicted_events=[],
                true_events=[Event(0, 12)],
                recording_seconds=3600,
            ),
        ]
        aggregate = aggregate_patient_results(results)
        self.assertEqual(aggregate["patient_count"], 2.0)
        self.assertEqual(aggregate["macro_sensitivity"], 0.5)
        self.assertEqual(aggregate["micro_sensitivity"], 0.5)
        lower, upper = bootstrap_ci(results, metric="macro_sensitivity", n_resamples=200)
        self.assertLessEqual(lower, aggregate["macro_sensitivity"])
        self.assertGreaterEqual(upper, aggregate["macro_sensitivity"])

    def test_csv_validation_and_label_parsing(self):
        validate_csv_columns(["patient_id", "score", "seizure", "extra"])
        with self.assertRaises(ValueError):
            validate_csv_columns(["patient_id", "score"])
        self.assertTrue(parse_bool_label("seizure"))
        self.assertFalse(parse_bool_label("background"))
        with self.assertRaises(ValueError):
            parse_bool_label("maybe")

    def test_evaluate_rows_groups_by_patient(self):
        rows = [
            {"patient_id": "a", "score": "0.1", "seizure": "0"},
            {"patient_id": "a", "score": "0.9", "seizure": "1"},
            {"patient_id": "a", "score": "0.95", "seizure": "1"},
            {"patient_id": "b", "score": "0.1", "seizure": "0"},
            {"patient_id": "b", "score": "0.8", "seizure": "0"},
        ]
        evaluations = evaluate_rows(
            rows,
            window_seconds=4,
            top_fraction=0.5,
            consecutive_windows=2,
        )
        self.assertEqual([evaluation.patient_id for evaluation in evaluations], ["a", "b"])
        self.assertEqual(evaluations[0].result.detected, 1)
        self.assertEqual(evaluations[1].result.seizures, 0)

    def test_event_report_rows_and_file_export(self):
        evaluation = evaluate_patient_windows(
            patient_id="chb01",
            scores=[0.1, 0.9, 0.95, 0.2],
            labels=[False, True, True, False],
            window_seconds=4,
            top_fraction=0.5,
            consecutive_windows=2,
        )
        rows = event_report_rows([evaluation])
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["record_type"] for row in rows}, {"prediction", "truth"})
        self.assertTrue(all(row["matched"] == "1" for row in rows))

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "events.csv"
            write_event_report(str(output_path), [evaluation])
            with output_path.open(newline="", encoding="utf-8") as handle:
                exported = list(csv.DictReader(handle))
        self.assertEqual(exported, rows)


if __name__ == "__main__":
    unittest.main()
