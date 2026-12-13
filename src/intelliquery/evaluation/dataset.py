"""Evaluation datasets: a corpus, questions with their evidence, and score gates.

Layout of a dataset directory:

    corpus/*.md     documents; a line `<!-- page -->` starts a new page
    cases.jsonl     one question per line (see `Case`)
    gates.toml      minimum scores, one table per mode (see `gates.py`)
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class DatasetError(ValueError):
    """The dataset directory is missing a file or holds an invalid entry."""


@dataclass(frozen=True)
class Evidence:
    """A place that supports the answer: a document, and optionally one page of it."""

    document: str
    page: int | None = None

    def __str__(self) -> str:
        return self.document if self.page is None else f"{self.document} p.{self.page}"


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    # Where the answer is found. Empty for a question the corpus cannot answer, which
    # the pipeline is expected to decline.
    evidence: tuple[Evidence, ...] = ()
    # Facts a correct answer states. Each is a tuple of acceptable phrasings.
    facts: tuple[tuple[str, ...], ...] = ()

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)


@dataclass(frozen=True)
class CorpusDocument:
    filename: str
    content: bytes


@dataclass
class Dataset:
    name: str
    root: Path
    documents: list[CorpusDocument] = field(default_factory=list)
    cases: list[Case] = field(default_factory=list)


def _case(raw: Any, line: int, filenames: set[str]) -> Case:
    if not isinstance(raw, dict):
        raise DatasetError(f"cases.jsonl line {line}: expected an object")
    try:
        case_id, question = str(raw["id"]), str(raw["question"]).strip()
    except KeyError as exc:
        raise DatasetError(f"cases.jsonl line {line}: missing {exc.args[0]!r}") from None
    if not question:
        raise DatasetError(f"case {case_id}: empty question")

    evidence = []
    for item in raw.get("evidence", []):
        document, page = item.get("document"), item.get("page")
        if document not in filenames:
            raise DatasetError(f"case {case_id}: evidence names unknown document {document!r}")
        if page is not None and (not isinstance(page, int) or page < 1):
            raise DatasetError(f"case {case_id}: page must be a positive integer")
        evidence.append(Evidence(document, page))

    facts = []
    for fact in raw.get("facts", []):
        variants = (fact,) if isinstance(fact, str) else tuple(fact)
        if not variants or not all(isinstance(v, str) and v.strip() for v in variants):
            raise DatasetError(f"case {case_id}: a fact must be a string or a list of strings")
        facts.append(variants)
    if facts and not evidence:
        raise DatasetError(f"case {case_id}: facts given for a question without evidence")
    return Case(case_id, question, tuple(evidence), tuple(facts))


def load_dataset(root: Path) -> Dataset:
    if not root.is_dir():
        raise DatasetError(f"{root} is not a directory")
    corpus = sorted((root / "corpus").glob("*.md"))
    if not corpus:
        raise DatasetError(f"{root / 'corpus'} holds no .md documents")
    documents = [CorpusDocument(path.name, path.read_bytes()) for path in corpus]
    filenames = {d.filename for d in documents}

    cases_path = root / "cases.jsonl"
    if not cases_path.is_file():
        raise DatasetError(f"{cases_path} is missing")
    cases: list[Case] = []
    for line, text in enumerate(cases_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not text.strip():
            continue
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"cases.jsonl line {line}: {exc.msg}") from None
        cases.append(_case(raw, line, filenames))
    if not cases:
        raise DatasetError(f"{cases_path} holds no cases")
    duplicates = {c.id for c in cases if sum(o.id == c.id for o in cases) > 1}
    if duplicates:
        raise DatasetError(f"duplicate case ids: {', '.join(sorted(duplicates))}")
    return Dataset(root.name, root, documents, cases)
