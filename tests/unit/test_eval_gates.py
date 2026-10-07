import pytest

from qa_platform.core.errors import EvaluationError
from qa_platform.evaluation.gates import (
    Threshold,
    evaluate_gate,
    load_baseline,
    load_thresholds,
    save_baseline,
)
from qa_platform.evaluation.models import CaseResult, MetricResult, SuiteResult

pytestmark = pytest.mark.unit


def make_result(values, metric="m", version="v1", run_ok=1.0):
    cases = [
        CaseResult(f"c{i}", [MetricResult(metric, v), MetricResult("run_ok", run_ok)])
        for i, v in enumerate(values)
    ]
    return SuiteResult("s", "d.jsonl", version, cases)


def status_of(report, metric):
    return next(r.status for r in report.rows if r.metric == metric)


def test_mean_below_threshold_fails_and_lists_the_weak_cases():
    report = evaluate_gate(make_result([1.0, 0.2]), {"m": Threshold(0.5, 0.8)})
    assert not report.passed and status_of(report, "m") == "FAIL"
    assert report.failing_cases[0].startswith("c1: m=0.20")


def test_passing_gate_and_pass_rate():
    report = evaluate_gate(make_result([1.0, 0.9]), {"m": Threshold(0.5, 0.8)})
    assert report.passed and report.rows[0].pass_rate == 1.0


def test_metrics_without_a_threshold_are_informational():
    report = evaluate_gate(make_result([0.0]), {})
    assert report.passed and status_of(report, "m") == "INFO"


def test_ignored_metrics_never_fail_the_gate():
    report = evaluate_gate(make_result([0.0]), {"m": Threshold(1.0, 1.0)}, ignore=frozenset({"m"}))
    assert report.passed and status_of(report, "m") == "IGNORED"
    assert report.failing_cases == []


def test_a_crashed_case_fails_the_default_run_ok_gate():
    assert not evaluate_gate(make_result([1.0], run_ok=0.0), {}).passed


def test_all_none_scores_are_skipped():
    result = make_result([None, None])
    assert status_of(evaluate_gate(result, {"m": Threshold(1.0, 1.0)}), "m") == "SKIP"


def test_regression_against_the_baseline_fails():
    baseline = {"dataset_version": "v1", "means": {"m": 0.9}}
    report = evaluate_gate(make_result([0.7]), {}, tolerance=0.05, baseline=baseline)
    assert not report.passed and "baseline" in report.rows[0].note
    assert evaluate_gate(make_result([0.88]), {}, tolerance=0.05, baseline=baseline).passed


def test_baseline_from_another_dataset_version_only_warns():
    baseline = {"dataset_version": "OLD", "means": {"m": 0.9}}
    report = evaluate_gate(make_result([0.1]), {}, baseline=baseline)
    assert report.passed and "different dataset version" in report.warnings[0]


def test_baseline_roundtrip(tmp_path):
    result = make_result([1.0, 0.5])
    save_baseline(result, tmp_path)
    saved = load_baseline("s", tmp_path)
    assert saved["means"]["m"] == 0.75 and saved["dataset_version"] == "v1"
    assert load_baseline("missing", tmp_path) is None


def test_thresholds_file_parsing_and_errors(tmp_path):
    good = tmp_path / "t.toml"
    good.write_text(
        "[baseline]\ntolerance = 0.1\n[rag.faithfulness]\ncase_min = 0.7\nmean_min = 0.8\n"
    )
    suites, tolerance = load_thresholds(good)
    assert tolerance == 0.1 and suites["rag"]["faithfulness"] == Threshold(0.7, 0.8)
    bad = tmp_path / "bad.toml"
    bad.write_text("[rag\n")
    with pytest.raises(EvaluationError):
        load_thresholds(bad)
    with pytest.raises(EvaluationError, match="not found"):
        load_thresholds(tmp_path / "nope.toml")
