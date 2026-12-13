import uuid

from intelliquery.answering.suggestions import suggest_questions

FIRST, SECOND = uuid.uuid4(), uuid.uuid4()


def test_headings_are_tidied_and_documents_take_turns() -> None:
    picked = suggest_questions(
        [
            (FIRST, "3 LLM Fundamentals", 900),
            (FIRST, "8 RAG Systems (Vector Stores)", 800),
            (FIRST, "A title with nothing under it", 40),
            (SECOND, "CV > SKILLS", 400),
        ]
    )

    assert picked == [
        (FIRST, "What are the key points of LLM Fundamentals?"),
        (SECOND, "What are the key points of Skills?"),
        (FIRST, "What are the key points of RAG Systems?"),
    ]


def test_no_more_than_the_limit_and_nothing_without_headings() -> None:
    many = [(FIRST, f"Part {letter}", 500) for letter in "ABCDEFG"]

    assert len(suggest_questions(many)) == 4
    assert suggest_questions([]) == []
