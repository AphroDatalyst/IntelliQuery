"""Evaluation datasets, scoring, gates and reports, without a database."""

import json
import math
import uuid
from pathlib import Path

import pytest

from intelliquery.db.models import ChunkModality
from intelliquery.evaluation.corpus import PAGE_BREAK, blank_png, parse_markdown
from intelliquery.evaluation.dataset import Case, DatasetError, Evidence, load_dataset
from intelliquery.evaluation.gates import MODES, check_gates, load_gates
from intelliquery.evaluation.lexical import LexicalEmbedder
from intelliquery.evaluation.metrics import (
    AnswerScore,
    CaseResult,
    RetrievalScore,
    aggregate,
    normalize,
    score_answer,
    score_retrieval,
)
from intelliquery.evaluation.report import to_json, to_markdown
from intelliquery.evaluation.runner import EvalReport
from intelliquery.ingestion.chunking import build_chunks
from intelliquery.ingestion.types import ElementKind
from intelliquery.retrieval import RetrievedChunk

HANDBOOK = Path(__file__).resolve().parents[2] / "evals" / "handbook"

ANSWERABLE = Case("a", "What is the limit?", (Evidence("manual.md", 2),), (("8 °C", "8 degrees"),))
UNANSWERABLE = Case("u", "What is the warranty?")


def chunk(filename: str = "manual.md", page: int = 2, **kwargs: object) -> RetrievedChunk:
    values: dict[str, object] = {
        "chunk_id": uuid.uuid4(),
        "document_id": uuid.uuid4(),
        "filename": filename,
        "modality": ChunkModality.TEXT,
        "content": "text",
        "page_number": page,
    }
    return RetrievedChunk(**{**values, **kwargs})  # type: ignore[arg-type]


def write_dataset(root: Path, cases: list[dict[str, object]]) -> Path:
    (root / "corpus").mkdir(parents=True)
    (root / "corpus" / "manual.md").write_text("# Manual\n\nText.\n", encoding="utf-8")
    (root / "cases.jsonl").write_text(
        "\n".join(json.dumps(case) for case in cases) + "\n", encoding="utf-8"
    )
    return root


# --- Dataset ---------------------------------------------------------------------


def test_the_bundled_dataset_loads_and_covers_both_kinds_of_question() -> None:
    dataset = load_dataset(HANDBOOK)

    assert dataset.name == "handbook"
    assert {d.filename for d in dataset.documents} == {
        "kelvra-k2-manual.md",
        "facility-handbook.md",
    }
    answerable = [c for c in dataset.cases if c.answerable]
    assert len(answerable) >= 15
    assert len(dataset.cases) - len(answerable) >= 5
    assert all(c.facts for c in answerable)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ({"id": "x", "question": "q", "evidence": [{"document": "other.md"}]}, "unknown document"),
        ({"id": "x", "question": "q", "facts": ["8"]}, "without evidence"),
        ({"id": "x", "question": " "}, "empty question"),
        ({"question": "q"}, "missing 'id'"),
        (
            {"id": "x", "question": "q", "evidence": [{"document": "manual.md", "page": 0}]},
            "positive integer",
        ),
    ],
)
def test_invalid_cases_are_rejected_with_the_reason(
    tmp_path: Path, case: dict[str, object], message: str
) -> None:
    with pytest.raises(DatasetError, match=message):
        load_dataset(write_dataset(tmp_path / "set", [case]))


def test_duplicate_case_ids_are_rejected(tmp_path: Path) -> None:
    cases: list[dict[str, object]] = [{"id": "x", "question": "q"}, {"id": "x", "question": "r"}]
    with pytest.raises(DatasetError, match="duplicate case ids: x"):
        load_dataset(write_dataset(tmp_path / "set", cases))


def test_a_dataset_without_a_corpus_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "corpus").mkdir()
    with pytest.raises(DatasetError, match=r"no \.md documents"):
        load_dataset(tmp_path)


# --- Corpus ----------------------------------------------------------------------


def test_markdown_becomes_pages_of_headings_text_and_captioned_tables() -> None:
    text = f"# Manual\n\n## Limits\n\nIntro line one\nline two.\n\n{PAGE_BREAK}\n\n"
    text += "Table: Profiles\n\n| A | B |\n|---|---|\n| 1 | 2 |\n"

    parsed = parse_markdown(text)

    assert [p.page_number for p in parsed.pages] == [1, 2]
    kinds = [(e.kind, e.page_number) for e in parsed.elements]
    assert kinds == [
        (ElementKind.HEADING, 1),
        (ElementKind.HEADING, 1),
        (ElementKind.TEXT, 1),
        (ElementKind.TABLE, 2),
    ]
    assert [e.level for e in parsed.elements[:2]] == [1, 2]
    assert parsed.elements[2].text == "Intro line one line two."
    assert parsed.elements[3].caption == "Profiles"


def test_the_bundled_corpus_chunks_into_sections_with_page_regions() -> None:
    text = (HANDBOOK / "corpus" / "kelvra-k2-manual.md").read_text(encoding="utf-8")
    chunks = build_chunks(parse_markdown(text).elements)

    tables = [c for c in chunks if c.modality is ChunkModality.TABLE]
    assert len(tables) == 2
    assert all(c.regions and c.page_number for c in chunks)
    assert any("Alarm limits" in c.section_path for c in tables)


def test_page_placeholder_is_a_png() -> None:
    assert blank_png().startswith(b"\x89PNG\r\n\x1a\n")


# --- Lexical embedder ------------------------------------------------------------


async def test_lexical_embeddings_are_deterministic_unit_vectors_that_rank_by_overlap() -> None:
    embedder = LexicalEmbedder(dimensions=256)
    query, near, far, empty = await embedder.embed(
        ["upper alarm limit", "The upper alarm limits of the cold room", "Firmware via USB-C", ""]
    )

    assert query == (await embedder.embed(["upper alarm limit"]))[0]
    assert math.isclose(sum(v * v for v in query), 1.0)
    assert sum(empty) == 1.0

    def cosine(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    assert cosine(query, near) > cosine(query, far)


# --- Scoring ---------------------------------------------------------------------


def test_normalize_treats_typographic_variants_as_equal() -> None:
    assert normalize(f"{chr(0x2212)}25{chr(0xA0)}°C") == normalize("-25 °c")


def test_retrieval_scores_rank_and_recall_by_page() -> None:
    two_pages = Case("m", "q", (Evidence("manual.md", 2), Evidence("handbook.md", 3)))
    results = [chunk(page=1), chunk(page=1, regions=[{"page": 1}, {"page": 2}]), chunk(page=9)]

    score = score_retrieval(two_pages, results)

    assert score.first_rank == 2
    assert score.reciprocal_rank == 0.5
    assert score.recall == 0.5
    assert score.hit_at(3)
    assert not score.hit_at(1)
    assert not score_retrieval(two_pages, [chunk(page=5)]).hit


def test_evidence_without_a_page_matches_any_page_of_its_document() -> None:
    case = Case("d", "q", (Evidence("manual.md"),))
    assert score_retrieval(case, [chunk(page=40)]).first_rank == 1


def test_answers_are_scored_on_facts_and_on_where_they_cite() -> None:
    cited = [chunk(page=2), chunk(page=7)]

    score = score_answer(ANSWERABLE, "It is 8 °C [1][2].", cited, abstained=False, verified=True)

    assert (score.citations, score.supported_citations) == (2, 1)
    assert score.facts_found == 1
    assert score.facts_missing == []
    other_wording = score_answer(ANSWERABLE, "Eight.", [], abstained=False, verified=False)
    assert other_wording.facts_missing == ["8 °C"]


def test_aggregate_scores_each_metric_over_the_cases_it_applies_to() -> None:
    right = CaseResult(
        ANSWERABLE,
        retrieval=RetrievalScore(first_rank=1, recall=1.0),
        answer=AnswerScore(False, True, citations=2, supported_citations=1, facts_found=1),
        latency_ms=100,
        input_tokens=10,
        output_tokens=5,
    )
    declined = CaseResult(
        ANSWERABLE,
        retrieval=RetrievalScore(first_rank=4, recall=1.0),
        answer=AnswerScore(True, False, citations=0, supported_citations=0, facts_found=0),
        latency_ms=300,
    )
    abstained = CaseResult(
        UNANSWERABLE,
        answer=AnswerScore(True, False, citations=0, supported_citations=0, facts_found=0),
        latency_ms=200,
    )

    metrics = aggregate([right, declined, abstained])

    assert metrics["retrieval.hit_rate"] == 1.0
    assert metrics["retrieval.hit_rate@1"] == 0.5
    assert metrics["retrieval.hit_rate@3"] == 0.5
    assert metrics["retrieval.mrr"] == 0.625
    assert metrics["answering.answer_rate"] == 0.5
    assert metrics["answering.correct_abstention"] == 1.0
    assert metrics["answering.citation_precision"] == 0.5
    assert metrics["answering.fact_recall"] == 0.5
    assert metrics["answering.verified_rate"] == 1.0
    assert (metrics["latency.p50_ms"], metrics["latency.p95_ms"]) == (200.0, 300.0)
    assert metrics["tokens.input"] == 10.0
    assert declined.problems == ["declined an answerable question"]
    assert right.problems == ["1 citation(s) outside the evidence"]


def test_a_retrieval_only_run_has_no_answering_metrics() -> None:
    result = CaseResult(ANSWERABLE, retrieval=RetrievalScore(first_rank=None, recall=0.0))
    metrics = aggregate([result])
    assert metrics == {
        "retrieval.hit_rate": 0.0,
        "retrieval.hit_rate@1": 0.0,
        "retrieval.hit_rate@3": 0.0,
        "retrieval.recall": 0.0,
        "retrieval.mrr": 0.0,
    }
    assert result.problems == ["evidence not retrieved"]


# --- Gates -----------------------------------------------------------------------


def test_gates_pass_fail_or_skip() -> None:
    results = check_gates(
        {"retrieval.mrr": 0.8, "retrieval.recall": 0.9, "answering.fact_recall": 0.7},
        {"retrieval.mrr": 0.8, "retrieval.recall": 0.5},
    )
    assert [(g.passed, g.skipped) for g in results] == [(True, False), (False, False), (True, True)]


def test_gate_files_are_validated(tmp_path: Path) -> None:
    path = tmp_path / "gates.toml"
    path.write_text('[offline]\n"retrieval.mrr" = 0.8\n', encoding="utf-8")
    assert load_gates(path, "offline") == {"retrieval.mrr": 0.8}
    assert load_gates(path, "models") == {}
    assert load_gates(tmp_path / "missing.toml", "offline") == {}

    path.write_text('[online]\n"retrieval.mrr" = 0.8\n', encoding="utf-8")
    with pytest.raises(DatasetError, match="unknown mode"):
        load_gates(path, "offline")
    path.write_text('[offline]\n"retrieval.mrr" = "high"\n', encoding="utf-8")
    with pytest.raises(DatasetError, match="must be a number"):
        load_gates(path, "offline")


def test_the_bundled_gates_name_only_metrics_that_exist() -> None:
    measured = aggregate(
        [
            CaseResult(
                ANSWERABLE,
                retrieval=RetrievalScore(first_rank=1, recall=1.0),
                answer=AnswerScore(False, True, citations=1, supported_citations=1, facts_found=1),
                latency_ms=1,
            ),
            CaseResult(
                UNANSWERABLE,
                answer=AnswerScore(True, False, citations=0, supported_citations=0, facts_found=0),
            ),
        ]
    )
    for mode in MODES:
        gates = load_gates(HANDBOOK / "gates.toml", mode)
        assert gates, f"no [{mode}] gates"
        assert set(gates) <= set(measured)
        assert all(0 < minimum <= 1 for minimum in gates.values())


# --- Report ----------------------------------------------------------------------


def test_reports_show_failed_gates_and_failing_cases() -> None:
    result = CaseResult(
        Case("pipe", "A | B?", (Evidence("manual.md", 2),)),
        retrieval=RetrievalScore(first_rank=None, recall=0.0),
    )
    metrics = aggregate([result])
    report = EvalReport(
        dataset="set",
        mode="offline",
        config={"cases": 1},
        results=[result],
        metrics=metrics,
        gates=check_gates({"retrieval.hit_rate": 0.9}, metrics),
    )

    markdown = to_markdown(report)
    data = to_json(report)

    assert "FAILED" in markdown
    assert "| `retrieval.hit_rate` | 90.0% | 0.0% | **FAIL** |" in markdown
    assert "A \\| B?" in markdown
    assert data["passed"] is False
    assert data["cases"][0]["problems"] == ["evidence not retrieved"]
