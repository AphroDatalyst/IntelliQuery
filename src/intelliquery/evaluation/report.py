"""Write an evaluation report as JSON (for tooling) and Markdown (for people and CI)."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from intelliquery.evaluation.runner import EvalReport

_PERCENT = ("retrieval.", "answering.")


def _cell(text: str) -> str:
    """Make text safe inside a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def _format(metric: str, value: float | None) -> str:
    if value is None:
        return "not measured"
    if metric.startswith(_PERCENT):
        return f"{value:.1%}"
    return f"{value:,.0f}"


def to_json(report: EvalReport) -> dict[str, Any]:
    return {
        "dataset": report.dataset,
        "mode": report.mode,
        "git_sha": report.git_sha,
        "run_id": str(report.run_id) if report.run_id else None,
        "passed": report.passed,
        "config": report.config,
        "metrics": report.metrics,
        "gates": [{**asdict(g), "passed": g.passed, "skipped": g.skipped} for g in report.gates],
        "cases": [
            {
                "id": r.case.id,
                "question": r.case.question,
                "answerable": r.case.answerable,
                "evidence": [str(e) for e in r.case.evidence],
                "retrieved": r.retrieved,
                "first_relevant_rank": r.retrieval.first_rank if r.retrieval else None,
                "answer": r.answer_text,
                "cited": r.cited,
                "answer_score": asdict(r.answer) if r.answer else None,
                "latency_ms": r.latency_ms,
                "problems": r.problems,
            }
            for r in report.results
        ],
    }


def to_markdown(report: EvalReport) -> str:
    verdict = "passed" if report.passed else "FAILED"
    lines = [
        f"## Evaluation: {report.dataset} ({report.mode}) {verdict}",
        "",
        ", ".join(f"{key}: `{value}`" for key, value in report.config.items()),
        "",
    ]
    if report.gates:
        lines += ["| Gate | Minimum | Actual | |", "|---|---:|---:|---|"]
        for gate in report.gates:
            mark = "skipped" if gate.skipped else ("pass" if gate.passed else "**FAIL**")
            lines.append(
                f"| `{gate.metric}` | {_format(gate.metric, gate.minimum)} "
                f"| {_format(gate.metric, gate.actual)} | {mark} |"
            )
        lines.append("")
    gated = {gate.metric for gate in report.gates}
    others = {k: v for k, v in report.metrics.items() if k not in gated}
    if others:
        lines += ["| Metric | Value |", "|---|---:|"]
        lines += [f"| `{k}` | {_format(k, v)} |" for k, v in others.items()]
        lines.append("")
    failing = [r for r in report.results if r.problems]
    lines.append(f"{len(report.results) - len(failing)} of {len(report.results)} cases clean.")
    if failing:
        lines += ["", "| Case | Question | Problems |", "|---|---|---|"]
        lines += [
            f"| `{r.case.id}` | {_cell(r.case.question)} | {_cell('; '.join(r.problems))} |"
            for r in failing
        ]
    return "\n".join(lines) + "\n"


def write_report(report: EvalReport, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path, markdown_path = directory / "report.json", directory / "report.md"
    json_path.write_text(json.dumps(to_json(report), indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(to_markdown(report), encoding="utf-8")
    return json_path, markdown_path
