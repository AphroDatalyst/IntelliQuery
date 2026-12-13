"""Ready-made questions, taken from the headings of the documents being searched."""

import re
import uuid
from collections.abc import Iterable, Sequence
from itertools import zip_longest

# A heading with less text than this under it (a title, a byline) is not worth asking about.
_MIN_SECTION_CHARS = 200
_MAX_HEADING_CHARS = 60


def _topic(section_path: str) -> str:
    """'4 Pick a Framework (A vs B)' -> 'Pick a Framework'; 'SKILLS' -> 'Skills'."""
    heading = section_path.split(" > ")[-1]
    heading = re.sub(r"^[\d.\s]+|\([^)]*\)", "", heading).strip(" :-")
    return heading.title() if heading.isupper() else heading


def suggest_questions(
    sections: Iterable[tuple[uuid.UUID, str, int]], limit: int = 4
) -> Sequence[tuple[uuid.UUID, str]]:
    """Pick questions from (document id, section path, characters under it) rows.

    Each document's longest sections come first, and documents take turns so that one
    large file does not fill every place.
    """
    topics: dict[uuid.UUID, dict[str, int]] = {}
    for document_id, section_path, size in sections:
        topic = _topic(section_path)
        if topic and len(topic) <= _MAX_HEADING_CHARS:
            by_topic = topics.setdefault(document_id, {})
            by_topic[topic] = by_topic.get(topic, 0) + size

    ranked = [
        [
            (document_id, f"What are the key points of {topic}?")
            for topic, size in sorted(by_topic.items(), key=lambda item: (-item[1], item[0]))
            if size >= _MIN_SECTION_CHARS
        ]
        for document_id, by_topic in topics.items()
    ]
    turns = (entry for round_ in zip_longest(*ranked) for entry in round_ if entry)
    return list(turns)[:limit]
