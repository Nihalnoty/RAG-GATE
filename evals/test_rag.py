"""DeepEval + pytest regression suite for the CloudScale API RAG pipeline."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag_engine import MODEL_NAME, answer_question  # noqa: E402
from evals.groq_judge import GroqJudge  # noqa: E402

DATASET_PATH = PROJECT_ROOT / "evals" / "golden_dataset.json"
REPORT_NAME = Path(os.getenv("REPORT_NAME", "").strip() or "latest_run.json").name
REPORT_PATH = PROJECT_ROOT / "evals" / "reports" / REPORT_NAME


def _load_dataset() -> tuple[dict, list[dict]]:
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases = data["test_cases"]

    raw_categories = os.getenv("EVAL_CATEGORIES")
    if raw_categories is not None and raw_categories.strip() != "":
        allowed = {
            cat.strip().lower()
            for cat in raw_categories.split(",")
            if cat.strip()
        }
        if allowed:
            cases = [
                case
                for case in cases
                if case["category"].strip().lower() in allowed
            ]

    raw_limit = os.getenv("EVAL_LIMIT")
    if raw_limit is not None and raw_limit.strip() != "":
        limit = int(raw_limit)
        if limit < 1:
            raise ValueError(f"EVAL_LIMIT must be >= 1, got {limit}")
        cases = cases[:limit]

    return data, cases


DATASET_META, SELECTED_CASES = _load_dataset()


def _build_metrics(judge: GroqJudge, category: str) -> dict[str, object]:
    # async_mode=False runs metrics sequentially to stay gentle on Groq RPM/TPM limits.
    metrics: dict[str, object] = {}
    if category != "unanswerable":
        metrics["contextual_recall"] = ContextualRecallMetric(
            threshold=0.8, model=judge, async_mode=False
        )
        metrics["contextual_precision"] = ContextualPrecisionMetric(
            threshold=0.75, model=judge, async_mode=False
        )

    metrics["faithfulness"] = FaithfulnessMetric(
        threshold=0.85, model=judge, async_mode=False
    )
    metrics["answer_relevancy"] = AnswerRelevancyMetric(
        threshold=0.8, model=judge, async_mode=False
    )
    return metrics


def _write_report(results: list[dict]) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    failed = total - passed
    latencies = [r["latency_ms"] for r in results if r.get("latency_ms") is not None]
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    metric_names = [
        "contextual_recall",
        "contextual_precision",
        "faithfulness",
        "answer_relevancy",
    ]
    metric_summary: dict[str, dict] = {}
    for name in metric_names:
        scores = [
            r["metrics"][name]["score"]
            for r in results
            if name in r.get("metrics", {}) and r["metrics"][name].get("score") is not None
        ]
        successes = [
            r["metrics"][name]["success"]
            for r in results
            if name in r.get("metrics", {}) and r["metrics"][name].get("success") is not None
        ]
        metric_summary[name] = {
            "avg_score": round(sum(scores) / len(scores), 4) if scores else None,
            "pass_rate": round(sum(1 for s in successes if s) / len(successes), 4)
            if successes
            else None,
            "count": len(scores),
        }

    report = {
        "dataset_version": DATASET_META["dataset_version"],
        "domain": DATASET_META["domain"],
        "model": MODEL_NAME,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "eval_categories": os.getenv("EVAL_CATEGORIES") or None,
        "eval_limit": os.getenv("EVAL_LIMIT") or None,
        "report_name": REPORT_NAME,
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": failed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "avg_latency_ms": avg_latency,
        "metric_summary": metric_summary,
        "results": results,
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")


@pytest.fixture(scope="session")
def judge() -> GroqJudge:
    return GroqJudge()


@pytest.fixture(scope="session")
def report_results() -> list[dict]:
    results: list[dict] = []
    yield results
    _write_report(results)


@pytest.mark.parametrize("case", SELECTED_CASES, ids=lambda c: c["id"])
def test_rag_case(
    case: dict,
    judge: GroqJudge,
    report_results: list[dict],
) -> None:
    rag_output = answer_question(case["input"])
    actual_output = rag_output["answer"]
    retrieval_context = rag_output["retrieval_context"]
    latency_ms = rag_output["latency_ms"]

    test_case = LLMTestCase(
        input=case["input"],
        actual_output=actual_output,
        expected_output=case["expected_output"],
        retrieval_context=retrieval_context,
    )

    metrics = _build_metrics(judge, category=case["category"])
    metric_results: dict[str, dict] = {}
    failures: list[str] = []
    error_message: str | None = None

    for name, metric in metrics.items():
        try:
            score = metric.measure(test_case)
            success = bool(metric.is_successful())
            reason = getattr(metric, "reason", None)
            metric_results[name] = {
                "score": round(float(score), 4) if score is not None else None,
                "threshold": metric.threshold,
                "success": success,
                "reason": reason,
            }
            if not success:
                failures.append(
                    f"{name}={metric_results[name]['score']} < {metric.threshold}"
                )
        except Exception as exc:
            error_message = f"{name}: {exc}"
            metric_results[name] = {
                "score": None,
                "threshold": metric.threshold,
                "success": False,
                "reason": str(exc),
            }
            failures.append(f"{name} errored ({exc})")

    passed = len(failures) == 0
    record = {
        "id": case["id"],
        "category": case["category"],
        "expected_context_topic": case["expected_context_topic"],
        "input": case["input"],
        "expected_output": case["expected_output"],
        "actual_output": actual_output,
        "retrieval_context": retrieval_context,
        "latency_ms": latency_ms,
        "passed": passed,
        "metrics": metric_results,
    }
    if error_message is not None:
        record["error"] = error_message

    report_results.append(record)
    _write_report(report_results)

    assert passed, f"{case['id']} ({case['category']}) failed: {', '.join(failures)}"
