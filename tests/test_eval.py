"""Tests for the 30-case evaluation suite."""

from __future__ import annotations

from eval.evaluate import run_evaluation


def test_evaluation_runs_30_cases_and_outperforms_baseline() -> None:
    report = run_evaluation()
    assert report["total_cases"] == 30
    assert report["mesh_pass"] == 30
    assert report["mesh_accuracy"] == 100.0
    assert report["mesh_pass"] > report["naive_pass"]
