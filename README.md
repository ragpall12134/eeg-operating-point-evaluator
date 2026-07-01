# EEG Operating Point Evaluator

A small command-line evaluator for EEG seizure-detection scores. It takes
window-level model outputs and reports the event-level quantities that matter
in cross-site validation:

- consecutive-window alarm smoothing
- per-patient self-calibrated thresholds
- seizure sensitivity
- precision
- false alarms per hour
- latency
- patient-level bootstrap confidence intervals
- optional event-level CSV reports

This repo is intentionally data-free. It contains no EEG recordings, labels,
or model weights; it is meant to sit next to a research pipeline that has
already produced window-level scores.

## Why it exists

Window AUC is useful during model development, but it does not answer the
question clinicians and reviewers usually ask: "How many seizures were caught,
how late were the detections, and how many false alarms did the system create
per hour?" This evaluator keeps that conversion small, inspectable, and easy
to reuse across projects.

## CSV input

```csv
patient_id,score,seizure
chb01,0.12,0
chb01,0.91,1
chb01,0.94,1
```

## Run

```bash
python eeg_eval.py examples/sample_scores.csv \
  --window-seconds 4 \
  --top-fraction 0.01 \
  --consecutive-windows 2 \
  --event-report events.csv
```

Example output:

```text
patients: 2
recording hours: 0.009
seizures detected: 1/1
macro sensitivity: 1.000 (95% CI 1.000-1.000)
micro sensitivity: 1.000
macro precision: 0.500
micro precision: 0.500
macro false alarms/hour: 225.000 (95% CI 0.000-450.000)
micro false alarms/hour: 225.000
median latency: 4.0s
event report: events.csv
```

## Test

```bash
python -m unittest discover -s tests
```

## Install as a local CLI

```bash
python -m pip install -e .
eeg-eval examples/sample_scores.csv --window-seconds 4
```

## Notes

The evaluator treats events as half-open intervals `[start_s, end_s)`, which
keeps boundary behavior stable when a prediction ends exactly where a seizure
begins. Sensitivity is reported both as a patient-balanced macro average and a
pooled micro value. False alarms/hour are also reported both ways, because a
cross-site cohort may mix short seizure-containing recordings with longer
background recordings.
