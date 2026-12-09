"""Aggregate comparison metrics and export complete rows, including failures."""
import csv
import json
from pathlib import Path

from ..services import EvalRow
from ..validation import validate
from .runner import MODES


def _mean(values):
    usable = [value for value in values if value is not None]
    return sum(usable) / len(usable) if usable else None


def summarize(rows: list[EvalRow]) -> list[dict]:
    validate(list[EvalRow], rows)
    result = []
    for mode in MODES:
        group = [row for row in rows if row["mode"] == mode]
        scored = [row for row in group if "UNSCORED:" not in row["notes"]]
        result.append({"mode": mode, "cases": len(group), "scored": len(scored),
                       "unscored": len(group) - len(scored),
                       "execution_failures": sum(row["outcome"] == "failed" for row in group),
                       "correct_count": sum(row["correct"] for row in scored),
                       "accuracy": _mean(row["correct"] for row in scored),
                       "faithfulness": _mean(row["faithfulness"] for row in group),
                       "valid_citations": _mean(row["valid_citations"] for row in group),
                       "latency_ms": _mean(row["latency_ms"] for row in group),
                       "agent_calls": _mean(row["agent_calls"] for row in group),
                       "retrieval_rounds": None if mode == "direct_llm" else _mean(row["retrieval_rounds"] for row in group),
                       "tokens": _mean(row["tokens"] for row in group)})
    return result


def export_report(directory, rows: list[EvalRow], metadata: dict):
    """Save machine-readable JSON and CSV; failed rows remain available for inspection."""
    validate(list[EvalRow], rows)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    failures = [row for row in rows if not row["correct"] or row["valid_citations"] is False
                or (row["faithfulness"] is not None and row["faithfulness"] < 1.0)]
    for filename, value in (("run.json", {"metadata": metadata, "summary": summarize(rows), "rows": rows}),
                            ("failed_cases.json", failures)):
        (directory / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    with (directory / "rows.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(EvalRow.__annotations__))
        writer.writeheader()
        writer.writerows(rows)
    return directory
