# Evaluation

`intelliquery eval` measures how well the pipeline finds evidence and answers from it,
and fails when a score drops below its gate. CI runs it on every push and pull request.

## Datasets

A dataset is a directory under [evals/](../evals):

| File | Contents |
|---|---|
| `corpus/*.md` | The documents. Markdown headings, paragraphs and pipe tables; a line `<!-- page -->` starts a new page and `Table: ...` captions the next table. |
| `cases.jsonl` | One question per line, with the pages that answer it and the facts a correct answer states. A question with no `evidence` cannot be answered from the corpus, and the pipeline is expected to decline it. |
| `gates.toml` | Minimum scores, one table per mode. |

```json
{"id": "freezer-delay",
 "question": "How long must a freezer reading stay out of range before the alarm goes off?",
 "evidence": [{"document": "kelvra-k2-manual.md", "page": 2}],
 "facts": [["10 minutes", "10 min", "ten minutes"]]}
```

Each fact is a list of acceptable phrasings, compared after Unicode normalization and
case folding. `page` may be omitted to accept any page of the document.

The bundled `handbook` dataset is an original, fictional equipment manual and facility
handbook: 20 answerable questions (table lookups, figures in running text, one question
that needs both documents) and 6 that the documents cannot answer. The documents
deliberately share vocabulary (several alarm limits, several time periods) so that
ranking matters.

## How a run works

1. The corpus is indexed into a temporary collection through the same chunking,
   embedding and storage code that uploads use.
2. Every question is sent to retrieval, and in the default mode to the answer service.
3. Scores are computed, compared with the gates, written to `eval_runs` with the
   commit, and printed as Markdown (`--report DIR` also writes `report.json`).
4. The temporary collection is deleted, even when the run fails.

## Modes

| Command | Embedder | Answers | Use |
|---|---|---|---|
| `intelliquery eval evals/handbook --offline` | Deterministic lexical embedder | No | CI gate: identical results on every machine, no model server |
| `intelliquery eval evals/handbook --retrieval-only` | Configured | No | Compare embedders and rerankers |
| `intelliquery eval evals/handbook` | Configured | Configured chat model | Release check for a model or prompt change |

The offline embedder hashes words and character trigrams into a vector. It knows
nothing about meaning, so it is only a regression check for the retrieval machinery:
chunking, the full-text index, dense search, rank fusion. Model quality is measured by
the default mode.

## Metrics

Retrieval is scored on answerable questions. A retrieved chunk supports a question when
it comes from an evidence document and covers an evidence page.

| Metric | Meaning |
|---|---|
| `retrieval.hit_rate` | Some supporting chunk is among the results handed to the answer model (`INTELLIQUERY_RETRIEVAL_TOP_K`). |
| `retrieval.hit_rate@1`, `@3` | The same, within the first 1 or 3 results. |
| `retrieval.recall` | Share of each question's evidence pages that were retrieved, averaged. |
| `retrieval.mrr` | Mean reciprocal rank of the first supporting chunk. |
| `answering.answer_rate` | Answerable questions that were answered rather than declined. |
| `answering.correct_abstention` | Unanswerable questions that were declined. |
| `answering.citation_precision` | Citations, across all answers given, that point at an evidence page. |
| `answering.fact_recall` | Expected facts stated in the answer, averaged over questions that have facts. A declined question scores 0. |
| `answering.verified_rate` | Answers whose every citation passed the verification pass. |
| `latency.p50_ms`, `latency.p95_ms`, `tokens.input`, `tokens.output` | Cost of the run; reported, not gated. |

## Gates

`gates.toml` maps a metric to its minimum, per mode. A metric that the run did not
measure, such as answering in a retrieval-only run, is reported as skipped rather than
failed. The `[offline]` gates sit just below the deterministic scores, so any
regression fails CI. The `[models]` gates are the bar for a production chat model.
Small local models fall short of the answering gates, mostly by declining answerable
questions.

Exit codes: `0` all gates passed, `1` a gate was missed, `2` invalid dataset or missing
configuration. Pass `--no-gates` to report scores without failing.
