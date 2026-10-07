"""Turns QualityData into Markdown (for the CI summary) and one self-contained HTML file."""

from __future__ import annotations

import html
from dataclasses import dataclass, field

from qa_platform.reporting.collect import EXPECTED_SUITES, QualityData

TITLES = {
    "execution": "Execution accuracy (golden repo)",
    "calibration": "Judge calibration",
    "retrieval": "Retrieval evaluation",
    "rag": "RAG answer evaluation",
    "agent": "Agent evaluation",
    "feedback": "Feedback regressions",
    "generation": "Generated-test quality",
}
METRIC_HEADERS = ["metric", "mean", "n", "pass%", "min", "baseline", "status"]
MAX_FAILING_PER_SUITE = 10


@dataclass
class Section:
    title: str
    notes: list[str] = field(default_factory=list)
    headers: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)


def _num(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.0f}%"


def verdict(data: QualityData) -> str:
    if not data.suites:
        return "NO DATA"
    return "PASSED" if all(r.get("passed") for r in data.suites.values()) else "FAILED"


def build_sections(data: QualityData) -> list[Section]:
    summary = Section("Quality gates", headers=["suite", "dataset", "cases", "result"])
    for name in EXPECTED_SUITES:
        report = data.suites.get(name)
        if report is None:
            summary.rows.append([TITLES[name], "-", "-", "not run"])
        else:
            summary.rows.append(
                [
                    TITLES[name],
                    f"{report['dataset']}@{report['dataset_version']}",
                    str(len(report.get("cases", []))),
                    "PASSED" if report["passed"] else "FAILED",
                ]
            )
    sections = [summary]

    for name in EXPECTED_SUITES:
        report = data.suites.get(name)
        if report is None:
            continue
        cfg = report.get("config", {})
        section = Section(TITLES[name], headers=METRIC_HEADERS)
        section.notes.append(
            f"model {cfg.get('llm', '-')} | judge {cfg.get('judge', '-')} | "
            f"commit {cfg.get('git_sha') or '-'} | {report['_file']}"
        )
        section.notes += [f"warning: {w}" for w in report.get("warnings", [])]
        for row in report.get("gate", []):
            note = f" ({row['note']})" if row.get("note") else ""
            section.rows.append(
                [
                    row["metric"],
                    _num(row.get("mean")),
                    str(row.get("n", 0)),
                    _pct(row.get("pass_rate")),
                    _num(row.get("mean_min")),
                    _num(row.get("baseline")),
                    f"{row['status']}{note}",
                ]
            )
        sections.append(section)

    failing = Section("Cases below their threshold", headers=["suite", "case"])
    for name, report in data.suites.items():
        for line in report.get("failing_cases", [])[:MAX_FAILING_PER_SUITE]:
            failing.rows.append([name, line])
    if failing.rows:
        sections.append(failing)

    ex = data.executions
    execution = Section("Test execution (live runs)", headers=["run", "status", "failed tests"])
    execution.notes.append(f"{ex.get('runs', 0)} run(s): {ex.get('by_status') or 'none'}")
    execution.rows = [
        [f["run"], f["status"], ", ".join(f["failed_tests"]) or "-"]
        for f in ex.get("recent_failures", [])
    ]
    sections.append(execution)

    tools = Section(
        "Failed tool calls", headers=["tool", "reason", "count", "source", "example run"]
    )
    tools.notes.append("Includes evaluation runs. Human rejections are not counted.")
    tools.rows = [
        [t["tool"], t["reason"], str(t["count"]), t["source"], t["example_run"]]
        for t in data.tool_failures[:15]
    ]
    sections.append(tools)

    usage = data.llm_usage
    sections.append(
        Section(
            "LLM usage",
            notes=[
                f"{usage.get('calls', 0)} calls, {usage.get('tokens_in', 0)} tokens in, "
                f"{usage.get('tokens_out', 0)} out, "
                f"average {usage.get('avg_ms', 0):.0f} ms per call"
            ],
        )
    )
    return sections


def _md_cell(value: str) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def to_markdown(data: QualityData, sections: list[Section]) -> str:
    lines = [
        f"# Quality report: {verdict(data)}",
        "",
        f"Generated {data.generated_at}. Database window: last {data.window_hours} h.",
        "",
    ]
    for section in sections:
        lines += [f"## {section.title}", ""]
        lines += [f"- {note}" for note in section.notes]
        if section.notes:
            lines.append("")
        if section.rows:
            lines.append("| " + " | ".join(section.headers) + " |")
            lines.append("|" + "|".join("---" for _ in section.headers) + "|")
            lines += ["| " + " | ".join(_md_cell(c) for c in row) + " |" for row in section.rows]
            lines.append("")
    return "\n".join(lines)


CSS = (
    "body{font:14px system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem}"
    "table{border-collapse:collapse;width:100%;margin:.5rem 0 1.5rem}"
    "th,td{border:1px solid #8884;padding:4px 8px;text-align:left;font-size:13px}"
    "th{background:#8882}.bad{color:#c62828;font-weight:600}.good{color:#2e7d32;font-weight:600}"
)


def _html_cell(value: str) -> str:
    text = html.escape(str(value))
    val_str = str(value)
    css = "bad" if val_str.startswith("FAIL") else "good" if val_str.startswith("PASS") else ""
    return f'<td class="{css}">{text}</td>' if css else f"<td>{text}</td>"


def to_html(data: QualityData, sections: list[Section]) -> str:
    parts = [
        '<!doctype html><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width,initial-scale=1">',
        f"<title>Quality report: {verdict(data)}</title><style>{CSS}</style>",
        f"<h1>Quality report: {html.escape(verdict(data))}</h1>",
        f"<p>Generated {html.escape(data.generated_at)}. "
        f"Database window: last {data.window_hours} h.</p>",
    ]
    for section in sections:
        parts.append(f"<h2>{html.escape(section.title)}</h2>")
        if section.notes:
            parts.append(
                "<ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in section.notes) + "</ul>"
            )
        if section.rows:
            head = "".join(f"<th>{html.escape(h)}</th>" for h in section.headers)
            body = "".join(
                "<tr>" + "".join(_html_cell(c) for c in row) + "</tr>" for row in section.rows
            )
            parts.append(f"<table><tr>{head}</tr>{body}</table>")
    return "\n".join(parts)
