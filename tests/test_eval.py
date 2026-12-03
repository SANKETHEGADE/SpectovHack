"""Tests for the 50-case evaluation suite (including TF-IDF RAG baseline & OOD PyTorch eval)."""

from __future__ import annotations

from eval.evaluate import run_evaluation


def test_evaluation_runs_50_cases_and_outperforms_baselines() -> None:
    report = run_evaluation()
    assert report["total_cases"] == 50
    assert report["mesh_accuracy"] >= 94.0
    assert report["mesh_pass"] > report["naive_pass"]
    assert report["mesh_pass"] > report["tfidf_rag_pass"]
    assert report["ood_ml_evaluation"]["total_pairs"] == 20
    assert report["ood_ml_evaluation"]["accuracy"] >= 75.0
