"""Score retrieval and answers against a case's evidence and expected facts."""

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field

from intelliquery.evaluation.dataset import Case, Evidence
from intelliquery.retrieval import RetrievedChunk

# Minus sign, en and em dashes, no-break space: they differ from an answer's ASCII only
# typographically.
_EQUIVALENTS = str.maketrans({0x2212: "-", 0x2013: "-", 0x2014: "-", 0x00A0: " "})
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_EQUIVALENTS).casefold()
    return _SPACES.sub(" ", text).strip()


def chunk_pages(chunk: RetrievedChunk) -> set[int]:
    pages = {int(region["page"]) for region in chunk.regions if region.get("page") is not None}
    if chunk.page_number is not None:
        pages.add(chunk.page_number)
    return pages


def supports(chunk: RetrievedChunk, evidence: Evidence) -> bool:
    if chunk.filename != evidence.document:
        return False
    return evidence.page is None or evidence.page in chunk_pages(chunk)


def describe(chunk: RetrievedChunk) -> str:
    pages = sorted(chunk_pages(chunk))
    return f"{chunk.filename} p.{','.join(map(str, pages))}" if pages else chunk.filename


@dataclass
class RetrievalScore:
    # Rank (1 = best) of the first result that supports the answer; None when none does.
    first_rank: int | None
    # Share of the case's evidence found anywhere in the results.
    recall: float

    @property
    def hit(self) -> bool:
        return self.first_rank is not None

    @property
    def reciprocal_rank(self) -> float:
        return 1.0 / self.first_rank if self.first_rank else 0.0

    def hit_at(self, k: int) -> bool:
        return self.first_rank is not None and self.first_rank <= k


def score_retrieval(case: Case, chunks: Sequence[RetrievedChunk]) -> RetrievalScore:
    found = [any(supports(c, e) for c in chunks) for e in case.evidence]
    first = next(
        (rank for rank, c in enumerate(chunks, 1) if any(supports(c, e) for e in case.evidence)),
        None,
    )
    return RetrievalScore(first_rank=first, recall=sum(found) / len(found) if found else 0.0)


@dataclass
class AnswerScore:
    abstained: bool
    verified: bool
    citations: int
    # Citations that point at a page listed as evidence.
    supported_citations: int
    facts_found: int
    facts_missing: list[str] = field(default_factory=list)


def score_answer(
    case: Case, text: str, citations: Sequence[RetrievedChunk], *, abstained: bool, verified: bool
) -> AnswerScore:
    answer = normalize(text)
    missing = [
        variants[0]
        for variants in case.facts
        if abstained or not any(normalize(v) in answer for v in variants)
    ]
    return AnswerScore(
        abstained=abstained,
        verified=verified,
        citations=len(citations),
        supported_citations=sum(any(supports(c, e) for e in case.evidence) for c in citations),
        facts_found=len(case.facts) - len(missing),
        facts_missing=missing,
    )


@dataclass
class CaseResult:
    case: Case
    retrieved: list[str] = field(default_factory=list)
    retrieval: RetrievalScore | None = None
    answer_text: str | None = None
    cited: list[str] = field(default_factory=list)
    answer: AnswerScore | None = None
    latency_ms: int | None = None
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def problems(self) -> list[str]:
        """Why this case counts against the scores; empty when it passed every check."""
        found: list[str] = []
        if self.retrieval is not None and self.case.answerable:
            if not self.retrieval.hit:
                found.append("evidence not retrieved")
            elif self.retrieval.recall < 1:
                found.append("some evidence not retrieved")
        if self.answer is not None:
            if self.case.answerable and self.answer.abstained:
                found.append("declined an answerable question")
            if not self.case.answerable and not self.answer.abstained:
                found.append("answered a question the documents cannot answer")
            unsupported = self.answer.citations - self.answer.supported_citations
            if self.case.answerable and not self.answer.abstained and unsupported:
                found.append(f"{unsupported} citation(s) outside the evidence")
            if self.answer.facts_missing and not self.answer.abstained:
                found.append("missing: " + "; ".join(self.answer.facts_missing))
        return found


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _percentile(values: Sequence[int], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return float(ordered[min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)])


def aggregate(results: Sequence[CaseResult]) -> dict[str, float]:
    """Dataset-level scores. A metric is absent when no case could measure it."""
    answerable = [r for r in results if r.case.answerable]
    retrieval = [r.retrieval for r in answerable if r.retrieval is not None]
    answered = [r for r in results if r.answer is not None]
    metrics: dict[str, float | None] = {
        # Supporting evidence anywhere in the results handed to the answer model.
        "retrieval.hit_rate": _mean([float(s.hit) for s in retrieval]),
        "retrieval.hit_rate@1": _mean([float(s.hit_at(1)) for s in retrieval]),
        "retrieval.hit_rate@3": _mean([float(s.hit_at(3)) for s in retrieval]),
        "retrieval.recall": _mean([s.recall for s in retrieval]),
        "retrieval.mrr": _mean([s.reciprocal_rank for s in retrieval]),
    }
    if answered:
        should_answer = [r.answer for r in answered if r.case.answerable and r.answer]
        should_decline = [r.answer for r in answered if not r.case.answerable and r.answer]
        given = [a for a in should_answer if not a.abstained]
        cited = sum(a.citations for a in given)
        facts = [r for r in answered if r.case.facts]
        latencies = [r.latency_ms for r in answered if r.latency_ms is not None]
        metrics |= {
            "answering.answer_rate": _mean([float(not a.abstained) for a in should_answer]),
            "answering.correct_abstention": _mean([float(a.abstained) for a in should_decline]),
            "answering.citation_precision": (
                sum(a.supported_citations for a in given) / cited if cited else None
            ),
            "answering.fact_recall": _mean(
                [r.answer.facts_found / len(r.case.facts) for r in facts if r.answer]
            ),
            "answering.verified_rate": _mean([float(a.verified) for a in given]),
            "latency.p50_ms": _percentile(latencies, 0.5),
            "latency.p95_ms": _percentile(latencies, 0.95),
            "tokens.input": float(sum(r.input_tokens for r in answered)),
            "tokens.output": float(sum(r.output_tokens for r in answered)),
        }
    return {name: round(value, 4) for name, value in metrics.items() if value is not None}
