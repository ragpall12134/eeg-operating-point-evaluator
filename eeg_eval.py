"""Event-level EEG seizure-detector evaluation utilities.

The module scores detector outputs computed elsewhere. It is useful for
cross-site experiments where window-level scores need to become event-level
metrics: sensitivity, false alarms per hour, precision, and latency.
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import csv
import random
from statistics import mean
from typing import Iterable, Sequence


REQUIRED_COLUMNS = {"patient_id", "score", "seizure"}
EVENT_REPORT_FIELDS = [
    "patient_id",
    "record_type",
    "start_s",
    "end_s",
    "duration_s",
    "matched",
    "latency_s",
    "threshold",
]


@dataclass(frozen=True)
class Event:
    """A half-open interval [start_s, end_s) in seconds."""

    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        if self.end_s < self.start_s:
            raise ValueError("event end_s must be >= start_s")

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def overlaps(self, other: "Event") -> bool:
        return self.start_s < other.end_s and other.start_s < self.end_s


@dataclass(frozen=True)
class PatientResult:
    patient_id: str
    seizures: int
    detected: int
    predicted_events: int
    false_alarms: int
    recording_hours: float
    latencies_s: tuple[float, ...]

    @property
    def sensitivity(self) -> float | None:
        return self.detected / self.seizures if self.seizures else None

    @property
    def false_alarms_per_hour(self) -> float:
        return self.false_alarms / self.recording_hours if self.recording_hours else 0.0

    @property
    def precision(self) -> float | None:
        if not self.predicted_events:
            return None
        return (self.predicted_events - self.false_alarms) / self.predicted_events

    @property
    def median_latency_s(self) -> float | None:
        if not self.latencies_s:
            return None
        return percentile(self.latencies_s, 50)


@dataclass(frozen=True)
class PatientWindowEvaluation:
    """Full per-patient evaluation state, including events and threshold."""

    patient_id: str
    threshold: float
    predicted_events: tuple[Event, ...]
    true_events: tuple[Event, ...]
    result: PatientResult


def percentile(values: Sequence[float], q: float) -> float:
    """Return the qth percentile using linear interpolation."""

    if not values:
        raise ValueError("percentile() requires at least one value")
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def self_calibrated_threshold(scores: Sequence[float], top_fraction: float) -> float:
    """Set a threshold that flags the top fraction of a patient's score distribution."""

    if not 0 < top_fraction < 1:
        raise ValueError("top_fraction must be between 0 and 1")
    return percentile(scores, 100 * (1 - top_fraction))


def threshold_grid(
    scores: Sequence[float], top_fractions: Sequence[float]
) -> dict[float, float]:
    """Compute several self-calibrated thresholds for operating-curve sweeps."""

    return {
        top_fraction: self_calibrated_threshold(scores, top_fraction)
        for top_fraction in top_fractions
    }


def events_from_binary_labels(
    labels: Sequence[int | bool], *, window_seconds: float
) -> list[Event]:
    """Convert binary window labels into contiguous events."""

    events: list[Event] = []
    start_index: int | None = None
    for index, value in enumerate(labels):
        active = bool(value)
        if active and start_index is None:
            start_index = index
        if not active and start_index is not None:
            events.append(Event(start_index * window_seconds, index * window_seconds))
            start_index = None
    if start_index is not None:
        events.append(Event(start_index * window_seconds, len(labels) * window_seconds))
    return events


def events_from_scores(
    scores: Sequence[float],
    *,
    threshold: float,
    window_seconds: float,
    consecutive_windows: int = 2,
) -> list[Event]:
    """Convert window scores into alarm events after consecutive-window smoothing."""

    if consecutive_windows < 1:
        raise ValueError("consecutive_windows must be >= 1")
    labels = [score >= threshold for score in scores]
    raw_events = events_from_binary_labels(labels, window_seconds=window_seconds)
    events: list[Event] = []
    for event in raw_events:
        run_windows = round(event.duration_s / window_seconds)
        if run_windows >= consecutive_windows:
            alert_start = event.start_s + (consecutive_windows - 1) * window_seconds
            events.append(Event(alert_start, event.end_s))
    return events


def score_patient(
    *,
    patient_id: str,
    predicted_events: Sequence[Event],
    true_events: Sequence[Event],
    recording_seconds: float,
) -> PatientResult:
    """Score event-level sensitivity, false alarms/hour, and latency for one patient."""

    detected = 0
    latencies: list[float] = []
    matched_pred_indices: set[int] = set()

    for truth in true_events:
        overlaps = [
            (idx, pred)
            for idx, pred in enumerate(predicted_events)
            if pred.overlaps(truth)
        ]
        if overlaps:
            detected += 1
            idx, pred = min(overlaps, key=lambda item: item[1].start_s)
            matched_pred_indices.add(idx)
            latencies.append(max(0.0, pred.start_s - truth.start_s))

    false_alarms = sum(
        1
        for idx, pred in enumerate(predicted_events)
        if idx not in matched_pred_indices and not any(pred.overlaps(t) for t in true_events)
    )

    return PatientResult(
        patient_id=patient_id,
        seizures=len(true_events),
        detected=detected,
        predicted_events=len(predicted_events),
        false_alarms=false_alarms,
        recording_hours=recording_seconds / 3600,
        latencies_s=tuple(latencies),
    )


def evaluate_patient_windows(
    *,
    patient_id: str,
    scores: Sequence[float],
    labels: Sequence[bool],
    window_seconds: float,
    top_fraction: float,
    consecutive_windows: int,
) -> PatientWindowEvaluation:
    """Evaluate one patient's window-level scores and labels."""

    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    if not scores:
        raise ValueError("each patient must have at least one score")

    threshold = self_calibrated_threshold(scores, top_fraction)
    predicted = tuple(
        events_from_scores(
            scores,
            threshold=threshold,
            window_seconds=window_seconds,
            consecutive_windows=consecutive_windows,
        )
    )
    truth = tuple(events_from_binary_labels(labels, window_seconds=window_seconds))
    result = score_patient(
        patient_id=patient_id,
        predicted_events=predicted,
        true_events=truth,
        recording_seconds=len(scores) * window_seconds,
    )
    return PatientWindowEvaluation(
        patient_id=patient_id,
        threshold=threshold,
        predicted_events=predicted,
        true_events=truth,
        result=result,
    )


def aggregate_patient_results(results: Sequence[PatientResult]) -> dict[str, float | None]:
    """Aggregate patient-level results with patient-balanced and pooled metrics."""

    if not results:
        raise ValueError("aggregate_patient_results() requires results")

    sensitivity_values = [
        result.sensitivity for result in results if result.sensitivity is not None
    ]
    precision_values = [
        result.precision for result in results if result.precision is not None
    ]
    latencies = [lat for result in results for lat in result.latencies_s]
    total_seizures = sum(result.seizures for result in results)
    total_detected = sum(result.detected for result in results)
    total_false_alarms = sum(result.false_alarms for result in results)
    total_predicted_events = sum(result.predicted_events for result in results)
    total_hours = sum(result.recording_hours for result in results)

    return {
        "patient_count": float(len(results)),
        "total_recording_hours": total_hours,
        "total_seizures": float(total_seizures),
        "total_detected": float(total_detected),
        "total_predicted_events": float(total_predicted_events),
        "total_false_alarms": float(total_false_alarms),
        "macro_sensitivity": mean(sensitivity_values) if sensitivity_values else None,
        "micro_sensitivity": (
            total_detected / total_seizures if total_seizures else None
        ),
        "macro_precision": mean(precision_values) if precision_values else None,
        "micro_precision": (
            (total_predicted_events - total_false_alarms) / total_predicted_events
            if total_predicted_events
            else None
        ),
        "macro_false_alarms_per_hour": mean(
            result.false_alarms_per_hour for result in results
        ),
        "micro_false_alarms_per_hour": (
            total_false_alarms / total_hours if total_hours else None
        ),
        "median_latency_s": percentile(latencies, 50) if latencies else None,
    }


def bootstrap_ci(
    results: Sequence[PatientResult],
    *,
    metric: str,
    n_resamples: int = 2000,
    seed: int = 13,
    ci: float = 0.95,
) -> tuple[float, float]:
    """Patient-level nonparametric bootstrap confidence interval."""

    if not results:
        raise ValueError("bootstrap_ci() requires results")
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(n_resamples):
        sample = [rng.choice(results) for _ in results]
        aggregate = aggregate_patient_results(sample)
        value = aggregate[metric]
        if value is not None:
            values.append(float(value))
    if not values:
        raise ValueError(f"metric {metric!r} was None for every bootstrap sample")
    alpha = (1 - ci) / 2
    return percentile(values, 100 * alpha), percentile(values, 100 * (1 - alpha))


def parse_bool_label(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "seizure"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "background", "nonseizure"}:
        return False
    raise ValueError(f"cannot parse seizure label {value!r}")


def validate_csv_columns(fieldnames: Sequence[str] | None) -> None:
    if fieldnames is None:
        raise ValueError("CSV is missing a header row")
    missing = REQUIRED_COLUMNS.difference(fieldnames)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"CSV is missing required columns: {missing_text}")


def evaluate_rows(
    rows: Iterable[dict[str, str]],
    *,
    window_seconds: float,
    top_fraction: float,
    consecutive_windows: int,
) -> list[PatientWindowEvaluation]:
    """Evaluate CSV-like rows with patient_id, score, and seizure columns."""

    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["patient_id"], []).append(row)

    evaluations: list[PatientWindowEvaluation] = []
    for patient_id, patient_rows in grouped.items():
        scores = [float(row["score"]) for row in patient_rows]
        labels = [parse_bool_label(row["seizure"]) for row in patient_rows]
        evaluations.append(
            evaluate_patient_windows(
                patient_id=patient_id,
                scores=scores,
                labels=labels,
                window_seconds=window_seconds,
                top_fraction=top_fraction,
                consecutive_windows=consecutive_windows,
            )
        )
    return evaluations


def score_rows(
    rows: Iterable[dict[str, str]],
    *,
    window_seconds: float,
    top_fraction: float,
    consecutive_windows: int,
) -> list[PatientResult]:
    """Backward-compatible helper returning only PatientResult objects."""

    return [
        evaluation.result
        for evaluation in evaluate_rows(
            rows,
            window_seconds=window_seconds,
            top_fraction=top_fraction,
            consecutive_windows=consecutive_windows,
        )
    ]


def load_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        validate_csv_columns(reader.fieldnames)
        return list(reader)


def event_report_rows(
    evaluations: Sequence[PatientWindowEvaluation],
) -> list[dict[str, str]]:
    """Create report rows for predictions and ground-truth seizure events."""

    rows: list[dict[str, str]] = []
    for evaluation in evaluations:
        threshold = f"{evaluation.threshold:.6g}"
        for prediction in evaluation.predicted_events:
            overlapping_truth = [
                truth for truth in evaluation.true_events if prediction.overlaps(truth)
            ]
            latency = ""
            if overlapping_truth:
                first_truth = min(overlapping_truth, key=lambda event: event.start_s)
                latency = f"{max(0.0, prediction.start_s - first_truth.start_s):.3f}"
            rows.append(
                _event_report_row(
                    evaluation.patient_id,
                    "prediction",
                    prediction,
                    matched=bool(overlapping_truth),
                    latency_s=latency,
                    threshold=threshold,
                )
            )
        for truth in evaluation.true_events:
            overlapping_predictions = [
                pred for pred in evaluation.predicted_events if pred.overlaps(truth)
            ]
            latency = ""
            if overlapping_predictions:
                first_prediction = min(
                    overlapping_predictions, key=lambda event: event.start_s
                )
                latency = f"{max(0.0, first_prediction.start_s - truth.start_s):.3f}"
            rows.append(
                _event_report_row(
                    evaluation.patient_id,
                    "truth",
                    truth,
                    matched=bool(overlapping_predictions),
                    latency_s=latency,
                    threshold=threshold,
                )
            )
    return rows


def _event_report_row(
    patient_id: str,
    record_type: str,
    event: Event,
    *,
    matched: bool,
    latency_s: str,
    threshold: str,
) -> dict[str, str]:
    return {
        "patient_id": patient_id,
        "record_type": record_type,
        "start_s": f"{event.start_s:.3f}",
        "end_s": f"{event.end_s:.3f}",
        "duration_s": f"{event.duration_s:.3f}",
        "matched": "1" if matched else "0",
        "latency_s": latency_s,
        "threshold": threshold,
    }


def write_event_report(path: str, evaluations: Sequence[PatientWindowEvaluation]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EVENT_REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(event_report_rows(evaluations))


def format_metric(value: float | None, *, digits: int = 3) -> str:
    return "NA" if value is None else f"{value:.{digits}f}"


def render_summary(
    aggregate: dict[str, float | None],
    *,
    sensitivity_ci: tuple[float, float],
    false_alarm_ci: tuple[float, float],
) -> str:
    """Render the CLI summary in a compact, copyable format."""

    lines = [
        f"patients: {int(aggregate['patient_count'] or 0)}",
        f"recording hours: {format_metric(aggregate['total_recording_hours'])}",
        (
            "seizures detected: "
            f"{int(aggregate['total_detected'] or 0)}/"
            f"{int(aggregate['total_seizures'] or 0)}"
        ),
        (
            "macro sensitivity: "
            f"{format_metric(aggregate['macro_sensitivity'])} "
            f"(95% CI {sensitivity_ci[0]:.3f}-{sensitivity_ci[1]:.3f})"
        ),
        f"micro sensitivity: {format_metric(aggregate['micro_sensitivity'])}",
        f"macro precision: {format_metric(aggregate['macro_precision'])}",
        f"micro precision: {format_metric(aggregate['micro_precision'])}",
        (
            "macro false alarms/hour: "
            f"{format_metric(aggregate['macro_false_alarms_per_hour'])} "
            f"(95% CI {false_alarm_ci[0]:.3f}-{false_alarm_ci[1]:.3f})"
        ),
        (
            "micro false alarms/hour: "
            f"{format_metric(aggregate['micro_false_alarms_per_hour'])}"
        ),
    ]
    if aggregate["median_latency_s"] is not None:
        lines.append(f"median latency: {aggregate['median_latency_s']:.1f}s")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="CSV with patient_id, score, seizure columns")
    parser.add_argument("--window-seconds", type=float, default=4.0)
    parser.add_argument("--top-fraction", type=float, default=0.01)
    parser.add_argument("--consecutive-windows", type=int, default=2)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--event-report", help="Optional path to write event-level CSV")
    args = parser.parse_args(argv)

    evaluations = evaluate_rows(
        load_csv(args.csv_path),
        window_seconds=args.window_seconds,
        top_fraction=args.top_fraction,
        consecutive_windows=args.consecutive_windows,
    )
    results = [evaluation.result for evaluation in evaluations]
    aggregate = aggregate_patient_results(results)
    sens_ci = bootstrap_ci(
        results,
        metric="macro_sensitivity",
        n_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    fa_ci = bootstrap_ci(
        results,
        metric="macro_false_alarms_per_hour",
        n_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )

    print(render_summary(aggregate, sensitivity_ci=sens_ci, false_alarm_ci=fa_ci))
    if args.event_report:
        write_event_report(args.event_report, evaluations)
        print(f"event report: {args.event_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
